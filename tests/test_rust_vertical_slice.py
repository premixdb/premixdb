"""End-to-end verification and parity tests for the Phase 2 Rust vertical slice."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from torch.utils.data import DataLoader

import premixdb as p
from premixdb.cli.main import _benchmark_sources, _demo_sources
from premixdb.rust_core import RustDecontaminate, RustPremixDB
from premixdb.training.reader import permutation as py_permutation

try:
    import _premixdb_core as _core
except ModuleNotFoundError:
    pytest.skip(
        "build the Rust extension first with `make rust-develop`",
        allow_module_level=True,
    )


def test_feistel_permutation_matches_python_bit_for_bit() -> None:
    for count in (1, 2, 7, 37, 1024):
        for seed in (0, 42, 2**63 - 1):
            for idx in range(min(count, 25)):
                assert _core.feistel_permutation(idx, count, seed) == py_permutation(
                    idx, count, seed
                )


def test_readme_pipeline_parity_between_rust_and_python(tmp_path: Path) -> None:
    """Verify identical filtering, decontamination, domain inventory, and PyTorch batch layout."""
    py_store = tmp_path / "py"
    rs_store = tmp_path / "rs"
    demo_sources = _demo_sources()
    bench_sources = _benchmark_sources()

    # Legacy Python execution on demo + benchmark
    with p.PremixDB(storage=py_store, progress=False) as py_db:
        py_demo = py_db.Corpus("demo", demo_sources)
        py_bench = py_db.Corpus("benchmark", bench_sources)
        py_query = py_demo.query(
            steps=[
                p.where(p.text.characters >= 100),
                p.dedupe(),
                p.where(p.quality.writing_style >= 0.8),
            ],
            decontaminate=p.Decontaminate(py_bench),
        )
        py_keys = [row["source_key"] for row in py_query.preview(limit=20)]
        py_mix = py_query.mix(
            domains=p.Topic,
            weights=p.RegMix(),
            tokens=3,
            splits=p.Splits(train=0.9, validation=0.05, test=0.05),
        )
        py_inventory = dict(py_mix.profile().domain_tokens)

    # Rust vertical slice execution on the exact same demo + benchmark inputs
    with RustPremixDB(storage=rs_store) as rs_db:
        rs_demo = rs_db.Corpus("demo", demo_sources)
        rs_bench = rs_db.Corpus("benchmark", bench_sources)
        assert rs_demo.profile().documents == 8
        assert rs_bench.profile().documents == 1

        rs_query = rs_demo.query(
            steps=[
                p.where(p.text.characters >= 100),
                p.dedupe(),
                p.where(p.quality.writing_style >= 0.8),
            ],
            decontaminate=RustDecontaminate(rs_bench),
        )
        rs_keys = [str(row["source_key"]) for row in rs_query.preview(limit=20)]
        assert set(rs_keys) == set(py_keys)
        assert rs_query.profile().output_documents == len(py_keys)

        rs_mix = rs_query.mix(
            domains=p.Topic,
            weights=p.RegMix(),
            tokens=3,
            splits=p.Splits(train=0.9, validation=0.05, test=0.05),
        )
        assert len(rs_mix) == 1
        assert rs_mix.profile().domain_tokens == py_inventory

        batch = next(iter(DataLoader(rs_mix[0].train.torch(), batch_size=1)))
        assert set(batch) == {"input_ids", "attention_mask", "labels"}
        assert tuple(batch["input_ids"].shape) == (1, 2048)
        assert tuple(batch["attention_mask"].shape) == (1, 2048)
        assert tuple(batch["labels"].shape) == (1, 2048)
        train_profile = rs_mix[0].train.profile()
        assert train_profile.content_tokens == 3
        expected_active = train_profile.content_tokens + train_profile.separator_tokens
        assert int(batch["attention_mask"].sum().item()) == expected_active
        assert bool((batch["labels"][batch["attention_mask"] == 0] == -100).all().item())


def test_python_enrichment_callback_union_streaming_and_read_only(tmp_path: Path) -> None:
    calls = 0

    def custom_provider(
        field_names: Sequence[str], documents: Sequence[tuple[str, str, str]]
    ) -> dict[str, dict[str, object]]:
        nonlocal calls
        calls += 1
        out: dict[str, dict[str, object]] = {}
        for name in field_names:
            if name == "quality.educational_value":
                out[name] = {
                    "Float64": [
                        2.5 if "science" in text.lower() else 0.3 for _, _, text in documents
                    ]
                }
            elif name == "weborganizer.topic":
                classes = [t.value for t in p.Topic]
                sci_idx = classes.index(p.Topic.SCIENCE_AND_TECH.value)
                lit_idx = classes.index(p.Topic.LITERATURE.value)
                vecs = []
                for _, _, text in documents:
                    row = [0.0] * len(classes)
                    row[sci_idx if "science" in text.lower() else lit_idx] = 10.0
                    vecs.append(row)
                out[name] = {"Vector": {"width": len(classes), "classes": classes, "values": vecs}}
        return out

    storage = tmp_path / "callback-store"
    sources = [
        p.Source(f"doc/{i}", f"Science article number {i} explaining physics and stars. " * 4)
        for i in range(6)
    ] + [p.Source(f"lit/{i}", f"A short note {i}.") for i in range(2)]

    with RustPremixDB(storage=storage, enrichment=custom_provider) as db:
        snap = db.Corpus("articles", sources)
        q1 = snap.query(steps=[p.where(p.quality.educational_value >= 1.0)])
        assert q1.profile().output_documents == 6
        # Second query reuses persisted column without calling provider again.
        q2 = snap.query(steps=[p.where(p.quality.educational_value >= 2.0)])
        assert q2.profile().output_documents == 6
        assert calls == 1

        mix = q1.mix(
            domains=p.Topic,
            weights=p.RegMix(seed=7),
            n_candidates=2,
            tokens=256,
            replacement=True,
            tokenizer=p.ByteTokenizer(),
            sequence_length=32,
            packing=p.Concat(separator=256, drop_remainder=False, pad_token=257),
        )
        assert len(mix) == 2
        assert calls == 2

        ds = mix[0]
        map_items = list(ds.train.torch())
        stream_rank0 = list(ds.train.torch(streaming=True, seed=9, rank=0, world_size=2))
        stream_rank1 = list(ds.train.torch(streaming=True, seed=9, rank=1, world_size=2))
        assert len(stream_rank0) + len(stream_rank1) == len(map_items)
        # Re-streaming with same seed reproduces identical order.
        stream_again = list(ds.train.torch(streaming=True, seed=9, rank=0, world_size=2))
        assert [x["input_ids"].tolist() for x in stream_rank0] == [
            x["input_ids"].tolist() for x in stream_again
        ]

    # Reopen read-only and verify reads succeed while writes fail with PermissionError.
    with RustPremixDB(storage=storage, read_only=True) as ro:
        assert ro.Corpus("articles").profile().documents == 8
        with pytest.raises(PermissionError):
            ro.Corpus("new", [p.Source("a", "forbidden")])
