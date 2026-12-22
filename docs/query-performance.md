# Query performance

PremixDB's embedded Rust core (`premixdb-core`) replaces the legacy multi-executor Python architecture (pure-Python scanner, prepared Arrow/Roaring bitplane indexes, and bounded preview executor) with a single unified columnar Rust engine operating directly over memory-mapped flat binary blobs.

## How Queries Execute

* **Snapshot metadata (`PMXMETA1`):** Snapshot capture writes contiguous little-endian `u64` arrays for `text.bytes` and `text.characters` alongside packed string sections for document IDs, corpus IDs, source keys, and content hashes. Filter-only queries open only `meta_blob` via `SnapshotMetaView` and never read or copy the packed UTF-8 text blob.
* **Flat binary enrichment columns (`PMXCOL1`):** Enrichment columns persist with validity bitsets and contiguous little-endian numeric arrays (`i64`/`u64`/`f64`), dictionary-encoded `u32` text codes, or contiguous `f64` matrices. `MappedColumn` scans these arrays directly in mmap without deserialization, preserving exact `i128` comparison precision above $2^{53}$ and excluding nulls from ordinary comparisons (including `!=`).
* **Compact `RoaringBitmap` query results (`PMXQRY1`):** Completed queries persist a serialized `RoaringBitmap` selection mask, `QueryProfile`, lineage metadata, and sparse `modified_texts` only when span-level excision mutates document text. Query preview uses `RoaringBitmap::select` for `O(limit)` pagination directly against mmap'd snapshots.
* **Memory-bounded dedupe & decontamination:** Exact whole-document deduplication hashes borrowed mmap text slices in parallel with `rayon` and spills automatically via external radix partitioning when exceeding its memory budget (256 MiB default).

## End-to-End 100k-Document Measurement

Run the reproducible benchmark with:

```sh
make benchmark
# or: uv run --no-sync python scripts/benchmark_rust_core.py --documents 100000
```

Measured December 22, 2026 on Linux x86_64 (Python 3.12.16, Rust 1.100.0 release build via `maturin develop --release`) over 100,000 synthetic documents (~400 B each, ~5% exact duplicates), comparing directly against the pre-Rust Python baselines recorded in the October 2026 measurements:

| Workload (100,000 documents) | Rust Core (`PMX*` mmap) | Legacy Python Baseline | Speedup |
| --- | ---: | ---: | ---: |
| Capture (parallel BLAKE3 + packed UTF-8 + `PMXMETA1`) | **1.729 s** | ~182.0 s | **~105x** |
| Filter narrow (`text.characters >= 700`, 39,342 docs) | **12.9 ms** | 46 ms indexed | **3.6x** |
| Filter half (`text.characters >= 500`, 76,316 docs) | **10.7 ms** | 42–123 ms indexed / 30,114 ms unindexed | **4–11x** vs indexed / **~2,814x** vs unindexed |
| Filter broad (`text.characters >= 350`, 100,000 docs) | **11.1 ms** | 42 ms indexed | **3.8x** |
| Exact document deduplication (99,474 unique docs) | **200.6 ms** | — | — |
| Mix & pack 500k byte tokens (244 × 2048 sequences) | **1,960.2 ms** | — | — |
| Zero-copy mmap read → PyTorch tensors (499,712 tokens) | **9.0 ms** | 242–594 ms codec round-trip | **~27–66x** |

Every filter measurement above includes Python request serialization, Rust query planning, mmap column scan, numeric field profiling, `RoaringBitmap` persistence, and SQLite catalog commit—with **zero** upfront index preparation pass.

Correctness coverage for flat binary columns, `> 2^53` integer precision, dictionary-encoded text filtering, external radix spill parity, `RoaringBitmap` query reopening, and read-only enforcement lives in `crates/premixdb-core/src/{columns,dedupe,decontaminate,engine,snapshot}.rs` and [`tests/test_core_behavior.py`](../tests/test_core_behavior.py).
