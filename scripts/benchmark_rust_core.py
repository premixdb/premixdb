"""Measure 100k-document capture, filtering, dedupe, mixing, and packing on the Rust core.

Compares directly against the pre-Rust Python baselines recorded in:
- docs/query-performance.md (100k docs: 182s capture, 42-123ms indexed / 30,114ms unindexed half-select)
- docs/serialization.md (token codec round-trip: 242-594ms)
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import premixdb as p


def _generate_sources(count: int) -> list[p.Source]:
    vocab = (
        "astrophysics",
        "oceanography",
        "compilers",
        "architecture",
        "linguistics",
        "botany",
        "economics",
        "cryptography",
    )
    out: list[p.Source] = []
    for i in range(count):
        topic = vocab[i % len(vocab)]
        # ~400 bytes per document with deterministic length variation and ~5% exact duplicates.
        key_idx = i if i % 20 != 0 else i - (i % 19)
        repeat = 4 + (key_idx % 8)
        text = f"Document {key_idx} about {topic}. " + (
            f"Research notes covering {topic} methods, data analysis, and reproducibility. "
            * repeat
        )
        out.append(p.Source(f"doc/{i:07d}", text))
    return out


def run_benchmark(num_docs: int = 100_000) -> dict[str, float]:
    sources = _generate_sources(num_docs)
    timings: dict[str, float] = {}

    with tempfile.TemporaryDirectory(prefix="premixdb-bench-") as tmp:
        storage = Path(tmp) / "store"
        with p.PremixDB(storage=storage, progress=False) as db:
            t0 = time.perf_counter()
            snap = db.Corpus("bench", sources)
            timings["capture_s"] = time.perf_counter() - t0

            # Narrow (~12.5%), half (~50%), broad (~87.5%) columnar filter queries.
            for label, threshold in (("narrow_ms", 700), ("half_ms", 500), ("broad_ms", 350)):
                t0 = time.perf_counter()
                q = snap.query(steps=[p.where(p.text.characters >= threshold)])
                timings[label] = (time.perf_counter() - t0) * 1000.0
                timings[f"{label}_out"] = float(q.profile().output_documents)

            # Exact document deduplication across all documents.
            t0 = time.perf_counter()
            deduped = snap.query(steps=[p.where(p.text.bytes > 0), p.dedupe()])
            timings["exact_dedupe_ms"] = (time.perf_counter() - t0) * 1000.0
            timings["exact_dedupe_out"] = float(deduped.profile().output_documents)

            # Mix + pack 500,000 byte tokens into 2048-token packed shards.
            t0 = time.perf_counter()
            mix = deduped.mix(
                tokens=500_000,
                tokenizer=p.ByteTokenizer(),
                sequence_length=2048,
                packing=p.Concat(drop_remainder=True),
            )
            timings["mix_pack_500k_byte_tokens_ms"] = (time.perf_counter() - t0) * 1000.0
            ds = mix[0]
            timings["packed_sequences"] = float(ds.train.profile().sequences)

            # Read all packed sequences through Rust mmap ShardReader (via TorchDataset).
            import torch  # noqa: F401 - exclude one-time PyTorch module import from read timing

            torch_ds = ds.train.torch()
            t0 = time.perf_counter()
            batches = torch_ds.__getitems__(range(len(torch_ds)))
            total_tokens = sum(int(item["input_ids"].numel()) for item in batches)
            timings["mmap_read_all_sequences_ms"] = (time.perf_counter() - t0) * 1000.0
            timings["read_tokens"] = float(total_tokens)

    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", "--docs", dest="docs", type=int, default=100_000)
    args = parser.parse_args()
    results = run_benchmark(args.docs)
    print(f"=== PremixDB Rust Core Benchmark ({args.docs:,} documents) ===")
    print(f"Capture:                 {results['capture_s']:.3f} s  (Python baseline: ~182.0 s)")
    print(
        f"Filter narrow (>=700ch): {results['narrow_ms']:.1f} ms  "
        f"({int(results['narrow_ms_out']):,} docs)"
    )
    print(
        f"Filter half   (>=500ch): {results['half_ms']:.1f} ms  "
        f"({int(results['half_ms_out']):,} docs; Python baseline: 42-123ms indexed / 30,114ms unindexed)"
    )
    print(
        f"Filter broad  (>=350ch): {results['broad_ms']:.1f} ms  "
        f"({int(results['broad_ms_out']):,} docs)"
    )
    print(
        f"Exact document dedupe:   {results['exact_dedupe_ms']:.1f} ms  "
        f"({int(results['exact_dedupe_out']):,} unique docs)"
    )
    print(
        f"Mix & pack 500k tokens:  {results['mix_pack_500k_byte_tokens_ms']:.1f} ms  "
        f"({int(results['packed_sequences'])} sequences x 2048)"
    )
    print(
        f"Mmap read all sequences: {results['mmap_read_all_sequences_ms']:.1f} ms  "
        f"({int(results['read_tokens']):,} tokens; Python codec baseline: 242-594ms)"
    )


if __name__ == "__main__":
    main()
