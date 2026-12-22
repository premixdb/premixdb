# Serialization & binary storage formats

PremixDB's embedded Rust core (`premixdb-core`) replaces the legacy Python/protobuf/worker-IPC/SQLite-cache stack (`proto/`, `grpcio-tools`, `engine/token_codec.py`, `schemas/binary.py`) with direct Rust execution and compact, content-addressed flat binary blobs mapped read-only via `memmap2`.

## Why Protobuf & Worker IPC Were Removed

In the pre-Rust Python architecture (October 2026 baselines below), `ProcessPoolExecutor` partition workers and ephemeral SQLite caches required serializing text, tokens, byte ranges, and dedupe evidence across process boundaries:

| Legacy Python Workload (128 docs / 157k tokens) | Legacy JSON | Legacy Protobuf |
| --- | ---: | ---: |
| Worker text round-trip | 7.68 ms | 3.70 ms |
| Worker tokens + per-token ranges round-trip | 968.06 ms | 454.63 ms |
| Worker dedupe evidence round-trip | 9.54 ms | 4.10 ms |
| Ephemeral token cache inserts + commit | 298.10 ms | 147.47 ms |

Moving execution into `premixdb-core` with `py.allow_threads` + `rayon` eliminates worker IPC serialization and ephemeral SQLite compute caches altogether. For training reads, PyTorch reads packed `u32`/`u8` shards directly through zero-copy mmap buffer views (`MmapBufferView`), reading **499,712 tokens into PyTorch tensors in 9.0 ms** (27–66x faster than the legacy 242–594 ms token codec round-trip).

## Current Binary Blob Layouts (`blobs/<prefix>/<blake3>.bin`)

All blobs are immutable, written atomically via temp file + `sync_all` + rename, content-addressed by BLAKE3 hex digest, and verified on open:

| Artifact | Magic / Format | Layout |
| --- | --- | --- |
| Snapshot text | Raw UTF-8 | Contiguous packed UTF-8 bytes of all documents in canonical key order |
| Snapshot offsets | Raw LE `u64` | `(N + 1)` little-endian `u64` byte offsets into the text blob |
| Snapshot metadata | `PMXMETA1` | `u32` count, contiguous LE `u64` `byte_len` & `char_len` arrays, and 4 packed `(u64 bytes_len, (N+1)*u64 offsets, UTF-8 bytes)` sections for `id`, `corpus_id`, `source_key`, `content_hash` |
| Enrichment columns | `PMXCOL1\0` | Type tag (`1=i64`, `2=u64`, `3=f64`, `4=bool`, `5=dict-text`, `6=vector`), `u32` length, validity bitset (`ceil(N/8)` bytes), and contiguous LE payload (or dictionary string table + contiguous `u32` codes for text) |
| Query results | `PMXQRY1\0` | `u32` bitmap length, native serialized `RoaringBitmap` selection mask, and compact JSON metadata (`QueryProfile`, lineage/contamination maps, and sparse `modified_texts` only if span excision mutated text) |
| Packed tokens & masks | Raw LE `u32` / `u8` | `sequences * sequence_length * 4` token bytes; `sequences * sequence_length` attention & loss mask bytes |
| Sequence span lineage | `PMXSPN1\0` | Interned `doc_id` and `corpus_id` string tables followed by per-sequence `(doc_ordinal, doc_id_idx, corpus_id_idx, doc_token_start, seq_pos, len)` `u32` tuples |

## Lazy Token-Byte Provenance

Rather than persisting per-token byte-range records for every packed token, `premixdb-core` stores compact `SequenceSpan` tuples (`PMXSPN1\0`) per sequence plus the dataset's content-addressed tokenizer blob. Calling `PackedSequence.token_ranges()` lazily loads only the documents referenced by that sequence, invokes `CoreTokenizer::encode_with_byte_offsets` natively in Rust, and returns exact UTF-8 byte ranges per token position.

## Canonical Identities & Catalog Metadata

* **Logical identities** (`corpus_id`, `document_id`, `snapshot_id`, `query_id`, `mix_id`, `dataset_id`) are computed via domain-separated BLAKE3 (`CanonicalHasher` in [`crates/premixdb-core/src/identity.rs`](../crates/premixdb-core/src/identity.rs)).
* **Catalog metadata** lives in one typed `rusqlite` SQLite database (`catalog.sqlite3`) with `serde_json` (`float_roundtrip` enabled) used only for small structured plans, profiles, and FFI summaries.
