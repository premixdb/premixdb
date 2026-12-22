# Storage format architecture & future options

## Current Rust Core Storage Formats

PremixDB's embedded Rust engine (`premixdb-core`) uses two unified storage primitives:

1. **One typed SQLite catalog (`catalog.sqlite3`)** via `rusqlite` with normalized tables (`corpora`, `snapshots`, `columns`, `queries`, `mixtures`, `datasets`).
2. **Immutable, BLAKE3 content-addressed flat binary blobs (`blobs/`)** mapped directly with `memmap2`:
   * **Snapshots:** packed UTF-8 text blob, contiguous little-endian `u64` byte offsets, and `PMXMETA1` flat binary document metadata (`byte_len`, `char_len`, IDs, corpus IDs, source keys, content hashes).
   * **Enrichment columns (`PMXCOL1`):** validity bitsets plus contiguous little-endian `i64`/`u64`/`f64` arrays, dictionary-encoded `u32` text codes, or contiguous `f64` vector matrices—scanned directly via mmap (`MappedColumn`) without deserialization.
   * **Query results (`PMXQRY1`):** serialized `RoaringBitmap` selection mask plus compact metadata and sparse text overrides only when span excision mutates text.
   * **Training shards:** raw little-endian `u32` token files, `u8` attention/loss masks (exposed via zero-copy `MmapBufferView` buffer protocol to PyTorch), and compact binary `PMXSPN1` document-span lineage (`SequenceSpan`).

See [architecture](architecture.md), [query performance](query-performance.md), and [serialization](serialization.md) for implementation details and benchmarks.

## Future Format Options (Vortex & Lance)

If future workloads require compressed on-disk columnar storage or cloud object-store tables beyond local mmap blobs:

* **Vortex** (`vortex-file`) is a strong candidate for compressed, zero-copy analytical column blobs behind `MappedColumn` in [`crates/premixdb-core/src/columns.rs`](../crates/premixdb-core/src/columns.rs) without changing PremixDB's catalog, `RoaringBitmap` selections, or provenance model.
* **Lance** (`lance`) is a broader candidate if PremixDB later delegates remote object-store corpus tables and vector ANN indexes to an external table format.
* **Training tokens** should remain raw little-endian `u32` token and `u8` mask shards so PyTorch DataLoader workers can read ranges directly via zero-copy mmap buffer views.
