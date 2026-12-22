"""Behavioral and parity tests for Phase 3 native Rust stats and fuzzy deduplication."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Sequence
from pathlib import Path

import pytest

import premixdb as p
from premixdb.rust_core import RustPremixDB

try:
    import _premixdb_core as _core
except ModuleNotFoundError:
    pytest.skip(
        "build the Rust extension first with `make rust-develop`",
        allow_module_level=True,
    )

ROOT = Path(__file__).resolve().parents[1]


def test_native_rust_text_stats_and_auto_query_execution(tmp_path: Path) -> None:
    docs = [
        p.Source("p0", "Scientific paper text. " * 30),
        p.Source("p1", "Scientific paper text. " * 60),
        p.Source("p2", "Scientific paper text. " * 90),
        p.Source("empty", ""),
    ]
    with RustPremixDB(storage=tmp_path / "stats-store") as db:
        snap = db.Corpus("papers", docs)
        query = snap.query(steps=[p.where(p.datatrove.n_words >= 200)])
        assert query.profile().output_documents == 2
        keys = {str(row["source_key"]) for row in query.preview(limit=10)}
        assert keys == {"p1", "p2"}

        all_words = snap.query(steps=[p.where(p.datatrove.n_words > 0)])
        summary = all_words.profile().field_summaries["datatrove.n_words"]
        assert summary["min"] == 120.0
        assert summary["max"] == 360.0
        assert summary["mean"] == 240.0


def test_native_rust_minhash_lsh_jaccard_cosine_and_csr_greedy(tmp_path: Path) -> None:
    base = (
        "The quick brown fox jumps over the lazy dog in a sunlit meadow near the quiet river "
        "while distant clouds drift slowly across the northern horizon."
    )
    near = (
        "The quick brown fox jumps over the lazy dog in a sunlit meadow near the quiet stream "
        "while distant clouds drift slowly across the northern horizon."
    )
    distinct = (
        "Quantum mechanics describes probabilistic wave functions of subatomic particles "
        "interacting across electromagnetic and nuclear fields."
    )

    cands = _core.minhash_lsh_candidates([base, near, distinct])
    assert (0, 1) in cands
    assert (0, 2) not in cands

    j_edges = _core.jaccard_edges([base, near, distinct], n=5, threshold=0.5, candidates=cands)
    assert j_edges == [(0, 1)]

    kept, dropped = _core.greedy_dedupe(3, j_edges, [0, 1, 2])
    assert kept == [0, 2]
    assert dropped == {1: 0}

    cos_edges = _core.cosine_edges(
        [[1.0, 0.0, 0.0], [0.99, 0.05, 0.0], [0.0, 1.0, 0.0], None],
        threshold=0.95,
    )
    assert cos_edges == [(0, 1)]

    # End-to-end Rust Engine indexed_dedupe & similarity_dedupe
    def emb_provider(
        field_names: Sequence[str], documents: Sequence[tuple[str, str, str]]
    ) -> dict[str, dict[str, object]]:
        vecs = []
        for _, key, _ in documents:
            if key in ("a", "b"):
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return {
            field_names[0]: {
                "Vector": {"width": 2, "classes": [], "values": vecs},
            }
        }

    with RustPremixDB(storage=tmp_path / "fuzzy-store", enrichment=emb_provider) as db:
        snap = db.Corpus(
            "crawl",
            [p.Source("a", base), p.Source("b", near), p.Source("c", distinct)],
        )
        lsh_q = snap.query(
            steps=[
                p.indexed_dedupe(
                    p.DedupeIndex.MINHASH_LSH, threshold=0.5, order_by=[p.object.uri.asc()]
                )
            ]
        )
        assert lsh_q.profile().output_documents == 2
        assert [str(r["source_key"]) for r in lsh_q.preview(limit=5)] == ["a", "c"]

        jaccard_q = snap.query(
            steps=[p.similarity_dedupe(n=5, threshold=0.5, order_by=[p.object.uri.asc()])]
        )
        assert jaccard_q.profile().output_documents == 2

        cosine_q = snap.query(
            steps=[
                p.similarity_dedupe(
                    embedding=p.embedding.harrier,
                    threshold=0.95,
                    order_by=[p.object.uri.asc()],
                )
            ]
        )
        assert cosine_q.profile().output_documents == 2


def test_pyproject_slimmed_default_dependencies() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    default_deps = " ".join(pyproject["project"]["dependencies"]).lower()
    for removed in (
        "datatrove",
        "spacy",
        "tldextract",
        "regex",
        "fsspec",
        "marin-dupekit",
        "pyarrow",
        "torch",
        "transformers",
        "sentence-transformers",
        "datasets",
    ):
        assert removed not in default_deps, f"{removed} should not be a default dependency"

    extras = pyproject["project"]["optional-dependencies"]
    assert {"torch", "models", "huggingface", "all"} <= set(extras)
    raw = json.loads(_core.compute_text_stats_json(["Hello world."]))
    assert raw[0]["n_words"] == 3
