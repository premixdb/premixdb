# Internals

```text
sources → snapshot → query → mixture recipe → candidate datasets → packed sequences
```

PremixDB runs as an embedded Rust core (`premixdb-core`, exposed via PyO3 + `maturin`) behind a thin Python UX layer (`src/premixdb/`). Recipes pin their inputs, policies, seeds, tokenizer digests, and explicit `ENGINE_VERSION`. Completed results are content-addressed with BLAKE3 and remain readable across restarts and read-only sessions.

## Storage & Execution

* **Catalog:** One typed `rusqlite` database (`catalog.sqlite3`) stores normalized tables for `corpora`, `snapshots`, `columns`, `queries`, `mixtures`, and `datasets`.
* **Content-addressed mmap blobs (`blobs/`):**
  * **Snapshots:** packed UTF-8 text, contiguous little-endian `u64` byte offsets, and flat binary `PMXMETA1` document metadata (`byte_len`, `char_len`, IDs, corpus IDs, source keys, content hashes).
  * **Columns:** flat binary `PMXCOL1` typed columnar files (validity bitsets + contiguous LE `i64`/`u64`/`f64` arrays, dictionary-encoded `u32` text codes, or contiguous `f64` matrices) scanned directly via `memmap2`.
  * **Queries:** compact binary `PMXQRY1` blobs storing a serialized `RoaringBitmap` selection mask, `QueryProfile`, lineage/contamination metadata, and sparse `modified_texts` only when span-level excision mutates document text.
  * **Datasets:** little-endian `u32` token shards, `u8` attention/loss masks, and compact binary `PMXSPN1` document-span lineage (`SequenceSpan`). Per-token UTF-8 byte ranges are reconstructed lazily on demand via `PackedSequence.token_ranges()`.
* **Parallelism & Memory Bounds:** `premixdb-py` releases the GIL (`py.allow_threads`) and runs parallel ingestion, stats, deduplication, decontamination, and tokenization via `rayon`. Exact document deduplication and decontamination spill automatically via external radix partitioning when exceeding their memory budget.
* **Training Reads:** `TorchDataset` and `StreamingDataset` read packed shards through zero-copy Python buffer-protocol views (`MmapBufferView`) over `ShardReader`'s memory-mapped files, using a deterministic 6-round BLAKE3 Feistel permutation for distributed streaming.

## Package Layout

| Code | Responsibility |
| --- | --- |
| [`crates/premixdb-core/`](../crates/premixdb-core/src/lib.rs) | Pure Rust storage, snapshot ingest, flat binary mmap columns, stats, dedupe, decontamination, RegMix/splits, `tokenizers` packing, and mmap shard reader |
| [`crates/premixdb-py/`](../crates/premixdb-py/src/lib.rs) | Thin PyO3 + `maturin` bindings releasing the GIL, exposing `Engine`, `ShardReader`, `MmapBufferView`, and progress callback bridges |
| [`src/premixdb/__init__.py`](../src/premixdb/__init__.py) | Public top-level exports |
| [`src/premixdb/db.py`](../src/premixdb/db.py) | `PremixDB`, `CorpusCollection`, `Snapshot`, `Query`, `DataMixture`, `Dataset`, `DatasetSplit`, `PackedSequence`, `TokenRange` |
| [`src/premixdb/expr.py`](../src/premixdb/expr.py) | Declarative expressions (`where`, `dedupe`, `Decontaminate`, `RegMix`, `Splits`, `Bounds`, field namespaces, sources, tokenizers) |
| [`src/premixdb/enrichment.py`](../src/premixdb/enrichment.py) | Packaged demo fixture and optional Python ML batch providers (`QuRating`, `WebOrganizer`, `Harrier`, fastText LID) |
| [`src/premixdb/torch.py`](../src/premixdb/torch.py) | Thin zero-copy `TorchDataset` and `StreamingDataset` wrappers over `ShardReader` buffer views |
| [`src/premixdb/cli.py`](../src/premixdb/cli.py) | Command-line entry point and interactive `premixdb shell` |

[`tests/test_architecture.py`](../tests/test_architecture.py) enforces these module boundaries, verifies zero legacy Python/protobuf imports, and asserts that importing `premixdb` never eagerly imports optional ML dependencies (`torch`, `transformers`, `datasets`, `sentence_transformers`, `IPython`).
