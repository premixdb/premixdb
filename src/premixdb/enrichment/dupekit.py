"""Native Rust BLAKE3 exact hash and MinHash/LSH evidence shards (replacing marin-dupekit)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence, cast

import _premixdb_core as _core
from premixdb.contracts import Metadata
from premixdb.enrichment.types import Document, check_documents, positive
from premixdb.v1 import index_pb2 as ix

if TYPE_CHECKING:
    from pyarrow import RecordBatch


@dataclass(frozen=True)
class DupekitIndex:
    """All-member evidence, never a keep/drop mask or a preselected winner.

    Computed natively in Rust via `_premixdb_core.compute_minhash_lsh_json`.
    Short documents have no fuzzy evidence rather than matching empty shingles.
    """

    num_perms: int = 128
    num_bands: int = 16
    ngram_size: int = 5
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("num_perms", "num_bands", "ngram_size"):
            positive(getattr(self, name), name)
        if self.num_perms % self.num_bands:
            raise ValueError("num_perms must be divisible by num_bands")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be uint64")

    @property
    def definition(self) -> dict[str, Metadata]:
        """Describe the pinned engine settings that determine output identity."""
        return {
            "provider": "premixdb-rust-minhash",
            "version": 1,
            "engine_version": _core.ENGINE_VERSION,
            "num_perms": self.num_perms,
            "num_bands": self.num_bands,
            "ngram_size": self.ngram_size,
            "seed": self.seed,
            "normalization": "none",
            "exact_hash": "blake3",
            "short_documents": "no_fuzzy_evidence",
            "approximate": True,
        }

    @property
    def indexes(self) -> tuple[ix.Index, ...]:
        """Return the deduplication evidence definitions produced for each document."""
        result = []
        for name, approximate in (("dupekit.exact_candidates", False), ("dupekit.lsh", True)):
            index = ix.Index(name=name, version=1, kind=ix.INDEX_LOOKUP, approximate=approximate)
            index.id = _core.blake3_digest(index.SerializeToString(deterministic=True))
            result.append(index)
        return tuple(result)

    cache_scope = "document"

    def compute(self, documents: Sequence[Document]) -> RecordBatch:
        """Compute exact BLAKE3 hashes, MinHash signatures, and LSH buckets natively in Rust."""
        import pyarrow as pa

        check_documents(documents)
        if not documents:
            return pa.record_batch(
                {
                    "id": pa.array([], type=pa.string()),
                    "exact_hash": pa.array([], type=pa.binary(32)),
                    "minhash": pa.array([], type=pa.list_(pa.uint64())),
                    "lsh_buckets": pa.array([], type=pa.list_(pa.uint64())),
                }
            )
        raw = cast(
            list[dict[str, object]],
            json.loads(
                _core.compute_minhash_lsh_json(
                    [doc.text for doc in documents],
                    num_perms=self.num_perms,
                    num_bands=self.num_bands,
                    ngram_size=self.ngram_size,
                    seed=self.seed,
                )
            ),
        )
        exact_hashes = [bytes(cast(list[int], item["exact_hash"])) for item in raw]
        signatures = [cast(list[int] | None, item["signature"]) for item in raw]
        buckets = [cast(list[int] | None, item["lsh_buckets"]) for item in raw]
        return pa.record_batch(
            {
                "id": pa.array([doc.id for doc in documents], type=pa.string()),
                "exact_hash": pa.array(exact_hashes, type=pa.binary(32)),
                "minhash": pa.array(signatures, type=pa.list_(pa.uint64())),
                "lsh_buckets": pa.array(buckets, type=pa.list_(pa.uint64())),
            }
        )
