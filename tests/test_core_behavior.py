"""Comprehensive behavioral tests for the Rust-backed PremixDB client."""

from __future__ import annotations

import gzip
import json
import pickle
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

import premixdb as p


def _synthetic_enrichment(
    field_names: Sequence[str], documents: Sequence[tuple[str, str, str]]
) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for name in field_names:
        if name == "weborganizer.topic":
            classes = [item.value for item in p.Topic]
            vals: list[list[float]] = []
            for _, key, text in documents:
                target = (
                    p.Topic.SCIENCE_AND_TECH
                    if "science" in key.lower() or "science" in text.lower()
                    else p.Topic.TRAVEL
                )
                vals.append([10.0 if c == target else 0.0 for c in p.Topic])
            out[name] = {"Vector": {"width": len(classes), "classes": classes, "values": vals}}
        elif name == "weborganizer.content_type":
            classes = [item.value for item in p.ContentType]
            vals = [
                [10.0 if c == p.ContentType.TUTORIAL else 0.0 for c in p.ContentType]
                for _ in documents
            ]
            out[name] = {"Vector": {"width": len(classes), "classes": classes, "values": vals}}
        elif name.startswith("quality."):
            out[name] = {"Float64": [0.9 if "good" in key else 0.2 for _, key, _ in documents]}
        elif name == "language.label":
            out[name] = {"Text": ["en" for _ in documents]}
        elif name.startswith("language."):
            out[name] = {"Float64": [0.95 for _ in documents]}
    return out


def test_snapshots_inheritance_jsonl_and_union(tmp_path: Path) -> None:
    jsonl_gz = tmp_path / "docs.jsonl.gz"
    with gzip.open(jsonl_gz, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "k1", "text": "alpha document"}) + "\n")
        handle.write(json.dumps({"id": "k2", "text": "beta document"}) + "\n")

    with p.PremixDB(storage=tmp_path / "store") as db:
        snap1 = db.Corpus("alpha", p.Source.read_jsonl(jsonl_gz, key_column="id"))
        assert snap1.profile().documents == 2
        assert snap1.status == p.ExecutionStatus.COMPLETED

        # Reopening by name returns the latest snapshot.
        assert db.Corpus("alpha").id == snap1.id

        # Incremental capture using base= inherits k1 and overrides k2 while adding k3.
        snap2 = db.Corpus(
            "alpha",
            [p.Source("k2", "beta updated"), p.Source("k3", "gamma document")],
            base=snap1,
        )
        assert snap2.id != snap1.id
        assert snap2.profile().documents == 3
        preview = {row["source_key"]: row["text"] for row in snap2.preview(limit=10)}
        assert preview == {
            "k1": "alpha document",
            "k2": "beta updated",
            "k3": "gamma document",
        }

        # Duplicate keys inside one capture fail fast.
        with pytest.raises(ValueError):
            db.Corpus("dup", [p.Source("same", "a"), p.Source("same", "b")])

        # Union queries combine multiple corpora cleanly.
        other = db.Corpus("other", [p.Source("o1", "other corpus document")])
        union_q = snap2.union(other).query(steps=[p.where(p.text.bytes > 0)])
        assert union_q.profile().output_documents == 4

        corpora = {str(item["name"]): str(item["latest_snapshot_id"]) for item in db.Corpus.list()}
        assert corpora["alpha"] == snap2.id
        assert corpora["other"] == other.id


def test_queries_filters_projections_and_document_ids(tmp_path: Path) -> None:
    docs = [
        p.Source("good_science", "Science explores the cosmos and physics."),
        p.Source("bad_science", "Science explores the cosmos and physics."),
        p.Source("good_travel", "Travel visits mountains, beaches, and cities."),
    ]
    with p.PremixDB(storage=tmp_path / "store", enrichment=_synthetic_enrichment) as db:
        snap = db.Corpus("web", docs)

        filtered = snap.query(
            steps=[
                p.where(p.quality.writing_style >= 0.8),
                p.where(p.topic.label == p.Topic.SCIENCE_AND_TECH),
                p.where(p.topic.science_and_tech > 0.5),
            ]
        )
        assert filtered.profile().output_documents == 1
        rows = filtered.preview(limit=10)
        assert [row["source_key"] for row in rows] == ["good_science"]

        # Exact document dedupe keeps the higher-quality copy via order_by.
        deduped = snap.query(
            steps=[p.dedupe(order_by=[p.quality.writing_style.desc(), p.object.uri.asc()])]
        )
        assert deduped.profile().output_documents == 2
        keys = {str(row["source_key"]) for row in deduped.preview(limit=10)}
        assert keys == {"good_science", "good_travel"}

        # Line-level dedupe removes duplicate lines across documents.
        line_snap = db.Corpus(
            "lines",
            [
                p.Source("a", "shared header\nunique line one"),
                p.Source("b", "shared header\nunique line two"),
            ],
        )
        line_q = line_snap.query(steps=[p.dedupe(algorithm="line")])
        line_texts = [str(row["text"]) for row in line_q.preview(limit=10)]
        assert sum(text.count("shared header") for text in line_texts) == 1

        # Filtering by explicit document IDs works.
        first_id = str(rows[0]["id"])
        by_id = snap.query(steps=[p.where(p.document_id.is_in([first_id]))])
        assert by_id.profile().output_documents == 1
        assert by_id.preview(limit=5)[0]["id"] == first_id


def test_decontamination_document_and_span_modes(tmp_path: Path) -> None:
    overlap = "one two three four five six seven eight nine ten eleven twelve thirteen"
    with p.PremixDB(storage=tmp_path / "store") as db:
        bench = db.Corpus("bench", [p.Source("b1", f"Question: {overlap} ?")])
        train = db.Corpus(
            "train",
            [
                p.Source("clean", "Completely unrelated clean training prose about gardens."),
                p.Source("dirty", f"Intro text before {overlap} and trailing text after."),
            ],
        )

        drop_doc = train.query(
            decontaminate=p.Decontaminate(
                bench, algorithm="ngram", n=13, granularity=p.RemovalUnit.DOCUMENT
            )
        )
        assert drop_doc.profile().output_documents == 1
        assert [row["source_key"] for row in drop_doc.preview(limit=5)] == ["clean"]

        excise_span = train.query(
            decontaminate=p.Decontaminate(
                bench, algorithm="ngram", n=13, granularity=p.RemovalUnit.SPAN
            )
        )
        assert excise_span.profile().output_documents == 2
        dirty_row = next(r for r in excise_span.preview(limit=5) if r["source_key"] == "dirty")
        assert overlap not in str(dirty_row["text"])
        assert "Intro text before" in str(dirty_row["text"])


def test_mixtures_bounds_regmix_tokenizers_and_torch_readers(tmp_path: Path) -> None:
    docs = [
        p.Source(f"science_{i}", f"Science paper {i} explains astrophysics and experiments. " * 6)
        for i in range(12)
    ] + [
        p.Source(f"travel_{i}", f"Travel guide {i} covers coastal trains and architecture. " * 6)
        for i in range(12)
    ]
    with p.PremixDB(storage=tmp_path / "store", enrichment=_synthetic_enrichment) as db:
        snap = db.Corpus("mix_corpus", docs)
        query = snap.query(steps=[p.where(p.text.bytes > 0)])

        # RegMix with Bounds and ByteTokenizer
        bounds = p.Bounds(
            lower={p.Topic.SCIENCE_AND_TECH.value: 0.25},
            upper={p.Topic.TRAVEL.value: 0.75},
        )
        mix = query.mix(
            domains=p.Topic,
            weights=p.RegMix(seed=7),
            bounds=bounds,
            n_candidates=3,
            tokens=128,
            replacement=True,
            tokenizer=p.ByteTokenizer(),
            sequence_length=16,
            packing=p.Concat(drop_remainder=False, pad_token=257),
        )
        assert len(mix) == 3
        assert len(mix[:2]) == 2
        for w in mix.weights:
            assert w[p.Topic.SCIENCE_AND_TECH.value] >= 0.25 - 1e-6
            assert w[p.Topic.TRAVEL.value] <= 0.75 + 1e-6
            assert sum(w.values()) == pytest.approx(1.0)

        ds = mix[0]
        assert ds.train.profile().content_tokens == 128
        first_seq = ds.train[0]
        assert first_seq.ordinal == 0
        assert len(first_seq.tokens) == 16
        assert first_seq.document_ids()

        # Map-style TorchDataset indexing, negative indexing, pickling, DataLoader
        torch_ds = ds.train.torch()
        assert len(torch_ds) == len(ds.train)
        assert torch.equal(torch_ds[-1]["input_ids"], torch_ds[len(torch_ds) - 1]["input_ids"])
        roundtripped = pickle.loads(pickle.dumps(torch_ds))
        assert torch.equal(roundtripped[0]["input_ids"], torch_ds[0]["input_ids"])
        batch = next(iter(DataLoader(torch_ds, batch_size=2, num_workers=0)))
        assert batch["input_ids"].shape == (2, 16)
        assert batch["labels"].shape == (2, 16)

        # Distributed StreamingDataset covers every sequence exactly once per epoch
        rank0 = list(ds.train.torch(streaming=True, seed=3, epoch=0, rank=0, world_size=2))
        rank1 = list(ds.train.torch(streaming=True, seed=3, epoch=0, rank=1, world_size=2))
        assert len(rank0) + len(rank1) == len(torch_ds)

        # Bundled GPT-2 tokenizer works end-to-end offline
        gpt2_ds = query.mix(
            tokenizer=p.GPT2Tokenizer(),
            sequence_length=32,
            size=p.Tokens(64),
        )[0]
        assert gpt2_ds.train.profile().content_tokens == 64
        assert gpt2_ds.train.preview(limit=1)


def test_read_only_and_closed_enforcement(tmp_path: Path) -> None:
    store = tmp_path / "ro-store"
    with p.PremixDB(storage=store) as db:
        snap = db.Corpus("alpha", [p.Source("a", "hello world")])
        q = snap.query()
        ds = q.mix(tokenizer=p.ByteTokenizer(), sequence_length=4)[0]
        expected_sequences = ds.profile().sequences

    with p.PremixDB(storage=store, read_only=True) as ro:
        assert ro.Corpus("alpha").id == snap.id
        assert ro._query(q.id).profile().output_documents == 1
        assert ro._dataset(ds.id).profile().sequences == expected_sequences
        with pytest.raises(PermissionError):
            ro.Corpus("beta", [p.Source("b", "nope")])
        with pytest.raises(PermissionError):
            ro._query(q.id).mix(tokenizer=p.ByteTokenizer(), sequence_length=4)

    with pytest.raises(ValueError, match="closed"):
        ro.Corpus.list()


def test_zero_copy_mmap_views_lazy_provenance_and_progress_callbacks(tmp_path: Path) -> None:
    store = tmp_path / "polish-store"
    events: list[tuple[str, int, int | None, str]] = []

    def on_progress(stage: str, completed: int, total: int | None, message: str) -> None:
        events.append((stage, completed, total, message))

    source_text = "Café résumé — Rust zero-copy provenance check!"
    with p.PremixDB(storage=store, progress=on_progress) as db:
        snap = db.Corpus("unicode", [p.Source("u1", source_text)])
        q = snap.query(steps=[p.where(p.text.characters >= 10)])
        assert q._provenance()

        mix = q.mix(
            tokenizer=p.GPT2Tokenizer(),
            sequence_length=32,
            splits=p.Splits(train=1.0, validation=0.0, test=0.0),
        )
        ds = mix[0]

        # Verify zero-copy MmapBufferView buffer protocol directly.
        reader = db._engine.open_shard_reader(ds.id)
        view = reader.window_token_view(0, 1)
        mv = memoryview(view)
        assert mv.readonly
        assert bytes(mv) == reader.sequence_token_bytes(0)
        assert len(view) == 32 * 4

        # Verify non-contiguous and contiguous TorchDataset __getitems__ match.
        torch_ds = ds.train.torch()
        assert torch.equal(torch_ds[0]["input_ids"], torch_ds.__getitems__([0])[0]["input_ids"])

        # Preview uses the dataset's persisted GPT-2 tokenizer (readable UTF-8 text).
        preview = ds.train.preview(limit=1)
        assert "Rust zero-copy" in str(preview[0]["text"])

    # Progress callback fired across capture, query, tokenize, and pack stages.
    stages = {stage for stage, _, _, _ in events}
    assert {"capture", "query", "tokenize", "pack"} <= stages

    # Verify lazy per-token UTF-8 byte ranges reconstruct original UTF-8 text in read-only mode.
    raw_bytes = source_text.encode("utf-8")
    with p.PremixDB(storage=store, read_only=True) as ro:
        seq = ro._dataset(ds.id).train[0]
        ranges = seq.token_ranges()
        assert len(ranges) == 32
        content_ranges = [r for r in ranges if r.document_id is not None]
        assert content_ranges
        reconstructed = b"".join(
            raw_bytes[r.start_byte : r.end_byte]
            for r in content_ranges
            if r.start_byte is not None and r.end_byte is not None
        )
        assert reconstructed == raw_bytes
        # Padding positions have no document provenance.
        assert ranges[-1].document_id is None
        assert ranges[-1].start_byte is None
