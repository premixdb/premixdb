# Rust Core Simplification Plan

Status: **Completed** (Phases 1–4 plus post-cutover binary mmap, radix spilling, zero-copy PyTorch buffer views, lazy provenance, progress callbacks, and documentation updates). Originally prepared against pre-Rust checkout `2f89e7c`.

> [!NOTE]
> All four phases and follow-up optimizations have landed:
> * **Legacy removal:** Deleted `proto/`, `grpcio-tools` build hooks, and the legacy Python `api/`, `engine/`, `runtime/`, `storage/`, `schemas/`, `fields/`, `enrichment/`, `training/`, `v1/`, `internal/` layers (-88% Python LOC, 0 `.proto` files; only `ipython` remains as a default runtime dependency).
> * **Native Rust core (`crates/premixdb-core` + `crates/premixdb-py`):** Flat binary mmap formats (`PMXMETA1`, `PMXCOL1`, `PMXQRY1`, `PMXSPN1`), unified `RoaringBitmap` query engine, memory-bounded external radix spilling for exact dedupe and decontamination, native Rust text stats + MinHash/LSH/Jaccard/Cosine/CSR greedy dedupe, direct `tokenizers` crate packing, zero-copy `MmapBufferView` Python buffer protocol for PyTorch, lazy per-token UTF-8 byte-range provenance (`PackedSequence.token_ranges()`), and Rust-to-Python progress callbacks.
> * **Verified 100k-doc release performance** ([`docs/query-performance.md`](query-performance.md)): **1.729 s** capture (~105x vs 182 s Python), **10.7 ms** half-selection filter (~2,814x vs 30.1 s unindexed Python; 4–11x faster than legacy prepared indexes with zero preparation), **200.6 ms** exact dedupe, and **9.0 ms** zero-copy mmap read of 500k tokens into PyTorch tensors (~27–66x vs legacy codec).

## 1. Objective & API Contract

Dramatically simplify PremixDB by moving the underlying data-processing engine into highly optimized Rust (`premixdb-core`, exposed via PyO3 + `maturin`) while keeping the public API documented in [`README.md`](../README.md) completely intact:

```python
import premixdb as p
from torch.utils.data import DataLoader

db = p.PremixDB()

mixtures = db.Corpus('demo').query(
    steps=[
        p.where(p.text.characters >= 100),
        p.dedupe(),
        p.where(p.quality.writing_style >= 0.8),
    ],
    decontaminate=p.Decontaminate(db.Corpus('benchmark')),
).mix(
    domains=p.Topic,
    weights=p.RegMix(),
    tokens=3,
    splits=p.Splits(train=0.9, validation=0.05, test=0.05),
)

next(iter(DataLoader(mixtures[0].train.torch(), batch_size=1)))
```

The interactive shell entry point (`uvx --python 3.12 premixdb shell`) with pre-bound `p`, `db`, and packaged `demo`/`benchmark` corpora also remains unchanged.

## 2. Diagnosis: Why the Codebase Is ~22,000 LOC Today

PremixDB currently spans **~22,037 lines across 120+ Python and Protobuf files**:

| Layer | Files | Lines | Primary Complexity Driver |
| --- | ---: | ---: | --- |
| `src/premixdb/runtime/` | 23 | 5,897 | Fake-RPC `Coordinator`, two thread pools, `ProcessPoolExecutor` partition IPC, 3rd preview executor, enrichment orchestration |
| `src/premixdb/engine/` | 24 | 4,670 | Pure-Python curation/packing, SQLite-as-compute-engine (`spill.py`), Roaring bitplane indexes (`analytics.py`), custom packed token codecs/caches |
| `src/premixdb/storage/` | 13 | 3,118 | Generic protobuf-blob SQLite KV (`MetadataStore`), 11 object namespaces, Arrow/bitmap block persistence, legacy `.ref` migrations |
| `src/premixdb/api/` | 15 | 2,480 | Protobuf-wrapping handles, async polling (`wait()` / `poll_interval`), read-only vs. writable executor split |
| `proto/` + `src/premixdb/schemas/` | 22 | 2,228 | 13 `.proto` files, `grpcio-tools` build hooks, protobuf ↔ Python translation & `UnknownFieldSet` checks |
| `src/premixdb/fields/` + `src/premixdb/enrichment/` | 14 | 2,256 | 577-line generated enum (`IntrinsicField`), heavy wrappers over `datatrove`/`spacy`/`dupekit`/`transformers` |
| `src/premixdb/training/` + `cli/` + top-level | 11 | 1,387 | PyTorch dataset readers, IPython shell, 96-symbol `__init__.py` |

Most of this code is **compensatory architecture** built to work around two issues:

1. **Python CPU and GIL bottlenecks** (documented in [`query-performance.md`](query-performance.md) and [`serialization.md`](serialization.md): 182 s to capture 100k docs, 30 s for an unindexed half-selection in Python) — which forced multi-process worker pools with protobuf disk IPC, ephemeral SQLite databases as join engines, multiple overlapping caches, and a second Roaring rank-bitplane query engine.
2. **Premature in-process RPC / control-plane ceremony** — modeling a local embedded library as a gRPC microservice with 13 `.proto` files, `Create*Request`/`Get*Request` dispatch, `Submission` idempotency tables, `ExecutionEvent` audit logging, and background submission/polling loops.

Moving execution into Rust lets us **delete entire subsystems** rather than porting them 1:1.

## 3. Seven High-Impact Simplifications

### 3.1 Delete the Multi-Process Partition Pipeline & Worker IPC (~1,500 LOC)

* **Remove:** `runtime/pipeline.py`, `runtime/partitions.py`, `runtime/partition_types.py`, `engine/token_codec.py`, `schemas/binary.py`, `proto/premixdb/internal/transport.proto`.
* **Rationale:** The 8 MiB disk-partitioned `ProcessPoolExecutor` pipeline, worker receipts, and protobuf transport envelopes exist solely to escape Python's GIL.
* **Rust replacement:** `py.allow_threads(|| ...)` + `rayon` provides zero-copy, shared-memory multi-core parallelism for ingestion, deduplication, decontamination, tokenization, and packing with zero IPC serialization or worker startup overhead.

### 3.2 Collapse Three Query Executors into One Columnar Rust Engine (~2,100 LOC)

* **Remove:** `engine/analytics.py`, `engine/indexed.py`, `storage/analytics.py`, `runtime/analytical_preparation.py`, `runtime/preview_execution.py`, `proto/premixdb/internal/analytics.proto`.
* **Rationale:** PremixDB currently maintains three separate query engines:
  1. Pure-Python record-by-record execution (`engine/queries.py`),
  2. Prepared Arrow + sorted-dictionary + Roaring rank-bitplane indexes (`engine/analytics.py`), built only because Python took 30 s to scan 100k rows, and
  3. A dedicated bounded streaming executor for `.preview()` (`runtime/preview_execution.py`).
* **Rust replacement:** A SIMD-vectorized columnar scan over contiguous mmap'd arrays (`u64`/`i64`/`f64`/`u32` dictionary codes) filters 100k rows in < 0.5 ms and 10M rows in a few milliseconds across cores. Keep `roaring::RoaringBitmap` for selection masks and drop rank bitplanes, bucket-code arrays, `PopulationIndex`/`FieldIndex` preparation passes, and dual-executor equivalence machinery. Preview is simply the same execution path with `.take(limit)`.

### 3.3 Replace SQLite-as-a-Compute-Engine & Fragmented Caches (~1,600 LOC)

* **Remove:** `engine/spill.py`, `engine/token_cache.py`, `engine/value_cache.py`, `storage/cache.py`.
* **Rationale:** Temporary SQLite databases are currently used to execute SQL self-joins for exact dedupe, LSH `candidate_pairs`, `jaccard_edges`, per-document `UNION` queries inside `greedy()`, and Python `struct.unpack` loops for `cosine_edges`. Alongside them sit two ephemeral SQLite caches and a 12-namespace manual Python LRU with hand-coded `__sizeof__` estimates.
* **Rust replacement:**
  * **Exact dedupe & n-gram decontamination:** Streaming `blake3` / rolling hashes over UTF-8 slices (`ahash::AHashMap`, spilling via external radix partitioning only when exceeding a memory budget).
  * **MinHash / LSH / Jaccard / Cosine / Greedy graph:** Contiguous Rust arrays, SIMD dot products, and CSR adjacency lists (no SQLite, no PyArrow → Python list → protobuf round-trips).
  * **Unified Rust-owned storage (two primitives):**
    1. One typed `rusqlite` catalog with normalized relational tables (`corpora`, `snapshots`, `queries`, `mixtures`, `datasets`, `columns`), replacing the generic protobuf-blob KV table in `MetadataStore`, `catalog_parents`, and legacy `.ref` migration code in `ObjectStore`.
    2. Content-addressed flat binary blobs (`memmap2`): packed UTF-8 text + `u64` offset table (replacing JSON manifests + 1 MiB JSON pages + framed text objects), flat typed columnar files for enrichment, and the existing little-endian `u32` token / `u8` mask shards for training.

### 3.4 Remove In-Process Protobuf / Fake-gRPC Ceremony & Polling (~3,000+ LOC)

* **Remove:** `proto/**/*.proto`, `grpcio-tools` build hooks (`src/_premixdb_build.py`), `schemas/requests.py`, `runtime/planner.py`, `Coordinator._operation`, `Submission` idempotency tables, `ExecutionEvent` audit tables, dual `_jobs`/`_admissions` thread pools, and `_Execution.wait()` polling loops.
* **Rationale:** Every local method call currently constructs protobufs, deep-copies them, walks `UnknownFieldSet`, serializes deterministically to hash, writes an `ExecutionEvent`, checks a `Submission` table, dispatches across two thread pools, and parses protobufs back into internal engine dataclasses.
* **Rust replacement:** Define the recipe IR (`QueryPlan`, `FilterExpr`, `DedupeSpec`, `DecontaminateSpec`, `MixSpec`, `Splits`) once in Rust with `serde` + canonical binary encoding (`postcard` or canonical JSON) hashed with `blake3` for content-addressed reuse. Execute synchronously on demand (like DuckDB or Polars) with an optional progress callback. If client/server RPC is needed later, add a thin `tonic` gRPC layer *around* `premixdb-core` instead of embedding RPC envelopes inside the local engine.

### 3.5 Move Tokenization, RegMix, Splitting & Packing End-to-End into Rust (~2,000 LOC)

* **Simplify:** `engine/datasets.py`, `engine/mixtures.py`, `runtime/datasets.py`, `runtime/mixing.py`, `runtime/split_datasets.py`, `storage/tokens.py`, `training/sequences.py`.
* **Key wins:**
  * Call HuggingFace's `tokenizers` **directly as a Rust crate**, eliminating Python ↔ Rust marshaling and removing the per-character Python UTF-8 offset loop in `HuggingFaceTokenizer.encode_with_offsets()` (Rust strings are already UTF-8, so offsets are native byte indices).
  * **Lazy token-byte provenance:** Storing per-token `TokenByteRange` protobufs for every packed token adds heavy CPU and disk overhead (`serialization.md`: 454 ms round-trip for 128 docs). Store compact document-span lineage per sequence `(doc_ordinal, doc_token_start, seq_pos, len)` and recompute exact per-token UTF-8 byte ranges lazily on demand when inspecting a specific sequence.
  * **Single-pass mixing & packing:** Run deterministic `RegMix` (Dirichlet/Gamma via `rand_chacha` + `rand_distr`), exact largest-remainder allocation (`u128` rational arithmetic instead of Python `Fraction`), deterministic hash-based train/val/test splits, and streaming `u32` token / `u8` mask shard emission in Rust.
  * **Zero-copy PyTorch adapter:** Keep `TorchDataset` and `StreamingDataset` as thin (~80-line) Python wrappers over a Rust mmap reader returning raw buffer views (`torch.frombuffer`).

### 3.6 Replace Heavy/Fragile Python Dependencies with Native Rust Crates

In [`pyproject.toml`](../pyproject.toml), platform-conditional dependency pins exist primarily for packages that are already Rust or trivial to implement natively:

| Current Python Dependency | Current Role | Rust / Simplified Replacement |
| --- | --- | --- |
| `tokenizers` (Python binding) | BPE / WordPiece tokenization | `tokenizers` crate directly in Rust |
| `blake3`, `pyroaring` | Content hashing, selection bitmaps | `blake3`, `roaring` crates directly in Rust |
| `marin-dupekit`, `pyarrow` | Exact hash, MinHash, LSH (`DupekitIndex`) | Native Rust MinHash + LSH (~150 LOC, zero Arrow marshaling) |
| `datatrove`, `spacy`, `tldextract`, `regex`, `fsspec` | 16 text/word statistics (`DataTroveFields`) | Single-pass Rust text stats (`unicode-segmentation`, > 1 GB/s) |
| `protobuf`, `grpcio-tools` | Local metadata & worker IPC | `serde` + `postcard` + `rusqlite` |
| `torch`, `transformers`, `sentence-transformers`, `datasets`, `fasttext-*` | Neural enrichment (`QuRating`, `WebOrganizer`, `Harrier`, LID) & `DataLoader` | Optional Python extras (`premixdb[torch]`, `premixdb[models]`) behind a small batch-compute provider callback |

### 3.7 Simplify Field Registration, Fingerprinting & Public Exports (~700 LOC)

* **Data-driven field registry:** Replace the 577-line generated `IntrinsicField` enum (`fields/catalog.py`) and `intrinsic.proto` (which hardcode all 176 fastText languages as protobuf enum values) with a ~60-line descriptor registry (`p.text.characters`, `p.quality.writing_style`, `p.Topic`, `p.language.en` / `p.language["en"]`) mapping onto typed string field names in Rust.
* **Explicit engine schema versioning:** `runtime/environment.py` currently hashes every `.py` file on disk, walks the transitive `importlib.metadata` dependency graph on import, and invokes `git rev-parse HEAD`. Replace this with an explicit `ENGINE_VERSION` plus pinned model/tokenizer asset digests so startup is instant and internal refactors do not silently invalidate cached artifacts.
* **Trim public exports:** Narrow `src/premixdb/__init__.py` from 96 symbols (including ~40 internal `*_pb2` classes) to the clean ergonomic API surface.

## 4. Target Architecture (~4,000–5,500 LOC Total vs. ~22,000 LOC)

```text
crates/
  premixdb-core/                # Pure Rust library (no Python dependency)
    src/
      store.rs                  # rusqlite catalog + content-addressed mmap blob store
      snapshot.rs               # Parallel JSONL/text ingest, blake3 doc IDs, packed UTF-8 + offsets
      columns.rs                # Flat mmap'd columnar enrichment store + SIMD filtering & stats
      dedupe.rs                 # Exact doc/line dedupe, MinHash/LSH, Jaccard/Cosine, greedy graph
      decontaminate.rs          # Streaming exact / line / word n-gram matching + byte-range excision
      stats.rs                  # Single-pass text & word statistics (replaces datatrove/spacy)
      mix.rs                    # Deterministic splits, domain token inventory, RegMix + allocation
      tokenize.rs               # Direct `tokenizers` crate + streaming u32/u8 shard packer
      reader.rs                 # Zero-copy mmap shard reader + deterministic Feistel permutation
  premixdb-py/                  # Thin PyO3 + maturin bindings (~300–500 LOC)
    src/lib.rs                  # Releases GIL, exposes Engine + buffer views + enrichment callback

python/premixdb/                # Thin Python UX layer (~1,000–1,500 LOC)
  __init__.py                   # README public exports
  db.py                         # PremixDB, Corpus/Snapshot, Query, DataMixture, Dataset, DatasetSplit
  expr.py                       # where, dedupe, Decontaminate, RegMix, Splits, field namespaces
  torch.py                      # Thin TorchDataset / StreamingDataset over Rust mmap buffers
  enrichment.py                 # Optional Python ML providers (QuRating, WebOrganizer, Harrier, demo fixture)
  cli.py                        # `premixdb shell` (demo/benchmark bootstrap + IPython)
```

## 5. Phased Migration Plan

### Phase 1: Workspace & Build Setup
* Add Cargo workspace (`crates/premixdb-core`, `crates/premixdb-py`) and switch build backend to `maturin` (or run side-by-side during transition).
* Keep `tests/test_readme_workflows.py` and the `README.md` example as the end-to-end acceptance contract.

### Phase 2: End-to-End Rust Vertical Slice
* Implement the complete README pipeline in `premixdb-core`:
  * Snapshot capture (`snapshot.rs`) + `rusqlite`/mmap store (`store.rs`)
  * Columnar filtering (`columns.rs`), exact dedupe (`dedupe.rs`), and 13-word n-gram decontamination (`decontaminate.rs`)
  * Packaged demo fixture & Python enrichment provider callback (`enrichment.py`)
  * `RegMix` candidate generation, splits, `tokenizers` packing (`mix.rs`, `tokenize.rs`)
  * Zero-copy shard reader (`reader.rs`) + `TorchDataset`/`StreamingDataset` (`torch.py`)
* Verify identical API behavior and outputs on `demo` and `benchmark` corpora and `premixdb shell`.

### Phase 3: Native Rust Stats & Fuzzy Deduplication
* Implement single-pass text/word statistics (`stats.rs`) and native MinHash/LSH, Jaccard, Cosine, and greedy dedupe (`dedupe.rs`).
* Remove `datatrove`, `spacy`, `tldextract`, `regex`, `fsspec`, `marin-dupekit`, and `pyarrow` from default runtime dependencies; move `torch`/`transformers`/`sentence-transformers`/`datasets` to optional extras.

### Phase 4: Legacy Layer Removal & Verification
* Port remaining behavioral tests (`tests/`) to validate the Rust-backed implementation.
* Remove legacy Python `engine/`, `runtime/`, `storage/`, `schemas/`, `proto/`, and `grpcio-tools` build scripts.
* Benchmark 100k+ document capture, filtering, dedupe, mixing, and packing against the baselines recorded in [`query-performance.md`](query-performance.md) and [`serialization.md`](serialization.md).
