"""Embedded PremixDB client backed directly by the Rust `_premixdb_core` engine."""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass, field
from itertools import islice
from os import PathLike, fspath
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Literal, cast, overload
from urllib.parse import urlsplit

from premixdb import _premixdb_core as _core
from premixdb.enrichment import (
    EnrichmentProvider,
    ensure_columns,
    packaged_gpt2_tokenizer_bytes,
)
from premixdb.expr import (
    Bounds,
    ByteTokenizer,
    Concat,
    ContentType,
    Decontaminate,
    DomainInput,
    ExecutionStatus,
    FieldDescriptor,
    GPT2Tokenizer,
    HuggingFaceSource,
    HuggingFaceTokenizerSpec,
    Language,
    QueryOp,
    RegMix,
    RemovalUnit,
    Source,
    SourceInput,
    Splits,
    TokenizerInput,
    Tokens,
    Topic,
)

if TYPE_CHECKING:
    from premixdb.torch import StreamingDataset, TorchDataset

ProgressCallback = Callable[[str, int, int | None, str], None]


# ---- Structured Profile & Sequence Records ----


@dataclass(frozen=True)
class SnapshotProfile:
    documents: int
    bytes: int
    characters: int


@dataclass(frozen=True)
class NumericBound:
    integer: int
    number: float


@dataclass(frozen=True)
class NumericDistribution:
    count: int
    nulls: int
    mean: float
    stddev: float
    minimum: NumericBound
    maximum: NumericBound


@dataclass(frozen=True)
class FieldDistribution:
    numeric: NumericDistribution | None = None


@dataclass(frozen=True)
class FieldProfile:
    name: str
    distributions: tuple[FieldDistribution, ...]


@dataclass(frozen=True)
class QueryProfile:
    input_documents: int
    output_documents: int
    output_bytes: int
    output_characters: int
    steps: list[dict[str, object]]
    field_summaries: dict[str, dict[str, object]]
    fields: tuple[FieldProfile, ...]


@dataclass(frozen=True)
class DatasetProfile:
    source_documents: int
    source_content_bytes: int
    source_characters: int
    document_occurrences: int
    planned_content_tokens: int
    content_tokens: int
    separator_tokens: int
    dropped_tokens: int
    padding_tokens: int
    sequences: int
    output_tokens: int
    source_tokens: dict[str, int]
    stratum_tokens: dict[str, int]
    planned_stratum_tokens: dict[str, int]
    documents_per_sequence: dict[int, int]
    boundary_crossing_sequences: int


@dataclass(frozen=True)
class MixCandidateProfile:
    index: int
    dataset_id: str
    weights: dict[str, float]
    tokens: dict[str, int]


@dataclass(frozen=True)
class MixProfile:
    domain_tokens: dict[str, int]
    population_tokens: int
    tokens: int
    pass_through: bool
    candidates: list[MixCandidateProfile]


@dataclass(frozen=True)
class TokenRange:
    """Lazily reconstructed UTF-8 byte-range provenance for one token in a packed sequence."""

    position: int
    token_id: int
    document_id: str | None
    start_byte: int | None
    end_byte: int | None


@dataclass(frozen=True)
class PackedSequence:
    """One packed training sequence with lazy document-span and token-byte provenance."""

    ordinal: int
    tokens: list[int]
    mask: list[bool]
    _spans: tuple[dict[str, object], ...]
    _db: PremixDB | None = field(default=None, repr=False, compare=False)
    _dataset_id: str | None = field(default=None, repr=False, compare=False)
    _global_ordinal: int | None = field(default=None, repr=False, compare=False)

    def document_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for span in self._spans:
            doc_id = cast(str, span["doc_id"])
            seen.setdefault(doc_id, None)
        return list(seen)

    def token_ranges(self) -> list[TokenRange]:
        """Lazily compute exact per-token UTF-8 byte offsets for this packed sequence."""
        if self._db is None or self._dataset_id is None or self._global_ordinal is None:
            raise ValueError("sequence is not attached to a stored dataset")
        self._db._require_open()
        raw = cast(
            list[dict[str, object]],
            json.loads(
                self._db._engine.sequence_token_ranges_json(self._dataset_id, self._global_ordinal)
            ),
        )
        return [
            TokenRange(
                position=cast(int, row["position"]),
                token_id=cast(int, row["token_id"]),
                document_id=cast(str | None, row["document_id"]),
                start_byte=cast(int | None, row["start_byte"]),
                end_byte=cast(int | None, row["end_byte"]),
            )
            for row in raw
        ]


def _check_uint(value: int, name: str, *, maximum: int | None = None) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must not exceed {maximum}")
    return value


def _parse_dataset_profile(raw: dict[str, object]) -> DatasetProfile:
    docs_per_seq_raw = cast(dict[str, int], raw.get("documents_per_sequence", {}))
    return DatasetProfile(
        source_documents=cast(int, raw["source_documents"]),
        source_content_bytes=cast(int, raw["source_content_bytes"]),
        source_characters=cast(int, raw["source_characters"]),
        document_occurrences=cast(int, raw["document_occurrences"]),
        planned_content_tokens=cast(int, raw["planned_content_tokens"]),
        content_tokens=cast(int, raw["content_tokens"]),
        separator_tokens=cast(int, raw["separator_tokens"]),
        dropped_tokens=cast(int, raw["dropped_tokens"]),
        padding_tokens=cast(int, raw["padding_tokens"]),
        sequences=cast(int, raw["sequences"]),
        output_tokens=cast(int, raw["output_tokens"]),
        source_tokens=cast(dict[str, int], raw.get("source_tokens", {})),
        stratum_tokens=cast(dict[str, int], raw.get("stratum_tokens", {})),
        planned_stratum_tokens=cast(dict[str, int], raw.get("planned_stratum_tokens", {})),
        documents_per_sequence={int(k): int(v) for k, v in docs_per_seq_raw.items()},
        boundary_crossing_sequences=cast(int, raw.get("boundary_crossing_sequences", 0)),
    )


def _build_field_profiles(summaries: dict[str, dict[str, object]]) -> tuple[FieldProfile, ...]:
    profiles: list[FieldProfile] = []
    for name, raw in sorted(summaries.items()):
        count = cast(int, raw.get("count", 0))
        nulls = cast(int, raw.get("nulls", 0))
        min_val = raw.get("min")
        max_val = raw.get("max")
        mean_val = raw.get("mean")
        std_val = raw.get("stddev")
        if (
            count > 0
            and isinstance(min_val, (int, float))
            and isinstance(max_val, (int, float))
            and isinstance(mean_val, (int, float))
            and isinstance(std_val, (int, float))
        ):
            dist = FieldDistribution(
                numeric=NumericDistribution(
                    count=count,
                    nulls=nulls,
                    mean=float(mean_val),
                    stddev=float(std_val),
                    minimum=NumericBound(integer=int(round(min_val)), number=float(min_val)),
                    maximum=NumericBound(integer=int(round(max_val)), number=float(max_val)),
                )
            )
        else:
            dist = FieldDistribution(numeric=None)
        profiles.append(FieldProfile(name=name, distributions=(dist,)))
    return tuple(profiles)


# ---- Dataset, Split, and Mixture Handles ----


class _DatasetBase:
    _db: PremixDB
    id: str
    _parent_id: str
    _cached_meta: dict[str, object] | None = None
    _cached_reader: _core.ShardReader | None = None
    _cached_spans: list[list[dict[str, object]]] | None = None

    def _window(self) -> tuple[int, int]:
        meta = self._metadata()
        total = cast(dict[str, object], meta["total_profile"])
        return 0, cast(int, total["sequences"])

    def _metadata(self) -> dict[str, object]:
        self._db._require_open()
        if self._cached_meta is None:
            self._cached_meta = cast(
                dict[str, object],
                json.loads(self._db._engine.dataset_metadata_json(self._parent_id)),
            )
        return self._cached_meta

    def _reader(self) -> _core.ShardReader:
        self._db._require_open()
        if self._cached_reader is None:
            self._cached_reader = self._db._engine.open_shard_reader(self._parent_id)
        return self._cached_reader

    def _all_spans(self) -> list[list[dict[str, object]]]:
        self._db._require_open()
        if self._cached_spans is None:
            self._cached_spans = cast(
                list[list[dict[str, object]]],
                json.loads(self._db._engine.dataset_spans_json(self._parent_id)),
            )
        return self._cached_spans

    @property
    def status(self) -> ExecutionStatus:
        return ExecutionStatus.COMPLETED

    def wait(self, *, timeout: float | None = None) -> _DatasetBase:
        del timeout
        return self

    def profile(self) -> DatasetProfile:
        meta = self._metadata()
        return _parse_dataset_profile(cast(dict[str, object], meta["total_profile"]))

    def __len__(self) -> int:
        start, stop = self._window()
        return stop - start

    def __getitem__(self, index: int) -> PackedSequence:
        if type(index) is not int:
            raise TypeError("sequence index must be an integer")
        start, stop = self._window()
        length = stop - start
        resolved = index + length if index < 0 else index
        if not 0 <= resolved < length:
            raise IndexError("sequence index out of range")
        ordinal = start + resolved
        reader = self._reader()
        seq_len = reader.sequence_length
        tok_bytes = reader.sequence_token_bytes(ordinal)
        mask_bytes = reader.sequence_attention_bytes(ordinal)
        tokens = list(struct.unpack(f"<{seq_len}I", tok_bytes))
        mask = [bool(b) for b in mask_bytes]
        all_spans = self._all_spans()
        return PackedSequence(
            ordinal=resolved,
            tokens=tokens,
            mask=mask,
            _spans=tuple(all_spans[ordinal]) if ordinal < len(all_spans) else (),
            _db=self._db,
            _dataset_id=self._parent_id,
            _global_ordinal=ordinal,
        )

    def __iter__(self) -> Iterator[PackedSequence]:
        for i in range(len(self)):
            yield self[i]

    def preview(
        self, *, limit: int = 3, offset: int = 0, max_characters: int = 1024
    ) -> list[dict[str, object]]:
        limit = _check_uint(limit, "limit", maximum=1000)
        offset = _check_uint(offset, "offset")
        max_characters = _check_uint(max_characters, "max_characters", maximum=1_000_000)
        total = len(self)
        if limit == 0 or offset >= total:
            return []
        out: list[dict[str, object]] = []
        end = min(total, offset + limit)
        for idx in range(offset, end):
            seq = self[idx]
            active_tokens = [tok for tok, m in zip(seq.tokens, seq.mask, strict=True) if m]
            decoded = self._db._engine.decode_dataset_tokens(self._parent_id, active_tokens)
            truncated = len(decoded) > max_characters
            out.append(
                {
                    "ordinal": idx,
                    "text": decoded[:max_characters],
                    "truncated": truncated,
                    "tokens": seq.tokens[:256],
                    "attention_mask": [int(m) for m in seq.mask[:256]],
                    "document_ids": seq.document_ids(),
                }
            )
        return out

    @overload
    def torch(
        self,
        *,
        streaming: Literal[False] = False,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> TorchDataset: ...
    @overload
    def torch(
        self,
        *,
        streaming: Literal[True],
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> StreamingDataset: ...
    @overload
    def torch(
        self,
        *,
        streaming: bool,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> TorchDataset | StreamingDataset: ...
    def torch(
        self,
        *,
        streaming: bool = False,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> TorchDataset | StreamingDataset:
        if type(streaming) is not bool:
            raise TypeError("streaming must be boolean")
        if not streaming and (
            seed != 0 or epoch != 0 or rank is not None or world_size is not None
        ):
            raise ValueError(
                "seed, epoch, rank and world_size require streaming=True; use a sampler for map-style data"
            )
        from premixdb.torch import StreamingDataset, TorchDataset

        window = self._window()
        if streaming:
            return StreamingDataset(
                self._db._storage,
                self._parent_id,
                window=window,
                seed=seed,
                epoch=epoch,
                rank=rank,
                world_size=world_size,
            )
        return TorchDataset(self._db._storage, self._parent_id, window=window)


class DatasetSplit(_DatasetBase):
    """Named immutable split view (`train`, `validation`, `test`) over a packed dataset."""

    def __init__(self, parent: Dataset, name: str) -> None:
        if name not in ("train", "validation", "test"):
            raise ValueError("split name must be train, validation, or test")
        self._db = parent._db
        self._parent = parent
        self._parent_id = parent.id
        self._split_name = name
        self.id = _core.blake3_hex(f"premixdb-dataset-view/v1\0{parent.id}\0{name}".encode())

    def _window(self) -> tuple[int, int]:
        meta = self._metadata()
        ranges = cast(dict[str, dict[str, int]], meta["split_ranges"])
        r = ranges[self._split_name]
        return r["start"], r["stop"]

    def profile(self) -> DatasetProfile:
        meta = self._metadata()
        split_profiles = cast(dict[str, dict[str, object]], meta["split_profiles"])
        return _parse_dataset_profile(split_profiles[self._split_name])

    def __repr__(self) -> str:
        return f"DatasetSplit(name={self._split_name!r}, parent={self._parent.id!r})"


class Dataset(_DatasetBase):
    """A packed dataset with `train`, `validation`, and `test` split views."""

    def __init__(self, db: PremixDB, dataset_id: str) -> None:
        self._db = db
        self.id = dataset_id
        self._parent_id = dataset_id

    @property
    def train(self) -> DatasetSplit:
        return DatasetSplit(self, "train")

    @property
    def validation(self) -> DatasetSplit:
        return DatasetSplit(self, "validation")

    @property
    def test(self) -> DatasetSplit:
        return DatasetSplit(self, "test")

    def __repr__(self) -> str:
        return f"Dataset(id={self.id!r})"


class DataMixture:
    """An ordered collection of packed datasets produced by `Query.mix(...)`."""

    def __init__(
        self,
        db: PremixDB,
        raw: dict[str, object],
        *,
        indices: SequenceABC[int] | None = None,
    ) -> None:
        self._db = db
        self._raw = raw
        self.id = cast(str, raw["mix_id"])
        candidates = cast(list[dict[str, object]], raw["candidates"])
        self._indices = tuple(range(len(candidates))) if indices is None else tuple(indices)

    @property
    def datasets(self) -> tuple[Dataset, ...]:
        return tuple(self)

    @property
    def weights(self) -> list[dict[str, float]]:
        candidates = cast(list[dict[str, object]], self._raw["candidates"])
        return [dict(cast(Mapping[str, float], candidates[i]["weights"])) for i in self._indices]

    def profile(self) -> MixProfile:
        raw_cands = cast(list[dict[str, object]], self._raw["candidates"])
        cands = [
            MixCandidateProfile(
                index=cast(int, raw_cands[i]["index"]),
                dataset_id=cast(str, raw_cands[i]["dataset_id"]),
                weights=dict(cast(Mapping[str, float], raw_cands[i]["weights"])),
                tokens=dict(cast(Mapping[str, int], raw_cands[i]["token_allocations"])),
            )
            for i in self._indices
        ]
        return MixProfile(
            domain_tokens=dict(cast(Mapping[str, int], self._raw["domain_inventory"])),
            population_tokens=cast(int, self._raw["population_tokens"]),
            tokens=cast(int, self._raw["tokens"]),
            pass_through=cast(bool, self._raw["pass_through"]),
            candidates=cands,
        )

    def preview(self, *, limit: int = 3, offset: int = 0) -> list[MixCandidateProfile]:
        limit = _check_uint(limit, "limit", maximum=1000)
        offset = _check_uint(offset, "offset")
        if limit == 0 or offset >= len(self):
            return []
        return self[offset : offset + limit].profile().candidates

    def __len__(self) -> int:
        return len(self._indices)

    @overload
    def __getitem__(self, index: int) -> Dataset: ...
    @overload
    def __getitem__(self, index: slice) -> DataMixture: ...
    def __getitem__(self, index: int | slice) -> Dataset | DataMixture:
        if isinstance(index, slice):
            return DataMixture(self._db, self._raw, indices=self._indices[index])
        if type(index) is not int:
            raise TypeError("candidate index must be an integer")
        candidates = cast(list[dict[str, object]], self._raw["candidates"])
        cand = candidates[self._indices[index]]
        return Dataset(self._db, cast(str, cand["dataset_id"]))

    def __iter__(self) -> Iterator[Dataset]:
        for i in range(len(self)):
            yield self[i]

    def __repr__(self) -> str:
        return f"DataMixture(id={self.id!r}, candidates={len(self)})"


# ---- Query, Snapshot, Corpus, and PremixDB Handles ----


class Query:
    """Materialized columnar query handle backed by `_premixdb_core`."""

    def __init__(
        self,
        db: PremixDB,
        snapshot_ids: tuple[str, ...],
        raw: dict[str, object],
    ) -> None:
        self._db = db
        self._snapshot_ids = snapshot_ids
        self._raw = raw
        self.id = cast(str, raw["query_id"])

    @property
    def status(self) -> ExecutionStatus:
        return ExecutionStatus.COMPLETED

    def wait(self, *, timeout: float | None = None) -> Query:
        del timeout
        return self

    def profile(self) -> QueryProfile:
        p_raw = cast(dict[str, object], self._raw["profile"])
        summaries = cast(dict[str, dict[str, object]], p_raw["field_summaries"])
        return QueryProfile(
            input_documents=cast(int, p_raw["input_documents"]),
            output_documents=cast(int, p_raw["output_documents"]),
            output_bytes=cast(int, p_raw["output_bytes"]),
            output_characters=cast(int, p_raw["output_characters"]),
            steps=cast(list[dict[str, object]], p_raw["steps"]),
            field_summaries=summaries,
            fields=_build_field_profiles(summaries),
        )

    def preview(
        self, *, limit: int = 3, offset: int = 0, max_characters: int = 1024
    ) -> list[dict[str, object]]:
        self._db._require_open()
        limit = _check_uint(limit, "limit", maximum=1000)
        offset = _check_uint(offset, "offset")
        max_characters = _check_uint(max_characters, "max_characters", maximum=1_000_000)
        return cast(
            list[dict[str, object]],
            json.loads(
                self._db._engine.query_preview(
                    self.id, offset=offset, limit=limit, max_characters=max_characters
                )
            ),
        )

    def _provenance(self) -> dict[str, dict[str, object]]:
        self._db._require_open()
        return cast(
            dict[str, dict[str, object]],
            json.loads(self._db._engine.query_provenance_json(self.id)),
        )

    def mix(
        self,
        *,
        domains: DomainInput | None = None,
        weights: Mapping[str, float] | RegMix | None = None,
        splits: Splits | None = None,
        size: Tokens | None = None,
        tokens: int | None = None,
        tokenizer: TokenizerInput | None = None,
        sequence_length: int = 2048,
        packing: Concat | None = None,
        bounds: Bounds | None = None,
        n_candidates: int = 1,
        replacement: bool = False,
        seed: int = 0,
    ) -> DataMixture:
        self._db._require_writable("plan mixtures")
        if size is not None:
            tokens = size.count if tokens is None else tokens
            if tokenizer is None and size.tokenizer is not None:
                tokenizer = size.tokenizer

        tok_bytes: bytes | None
        default_eos: int | None
        if tokenizer is None or isinstance(tokenizer, GPT2Tokenizer):
            tok_bytes = packaged_gpt2_tokenizer_bytes()
            default_eos = self._db._engine.token_to_id("<|endoftext|>", tok_bytes)
        elif isinstance(tokenizer, ByteTokenizer):
            tok_bytes = None
            default_eos = 256
        elif isinstance(tokenizer, HuggingFaceTokenizerSpec):
            tok_bytes = tokenizer.json_bytes
            default_eos = self._db._engine.token_to_id("<|endoftext|>", tok_bytes)
        else:
            raise TypeError(f"unsupported tokenizer: {tokenizer!r}")

        if packing is None:
            sep = default_eos
            pad = default_eos if tok_bytes is not None else 257
        elif isinstance(packing, Concat):
            sep = packing.separator
            pad = None if packing.drop_remainder else packing.pad_token
        else:
            raise TypeError(f"unsupported packing: {packing!r}")

        domain_spec: object
        needed_field: str | None = None
        if domains is None:
            domain_spec = "CorpusId"
        elif domains is Topic:
            needed_field = "weborganizer.topic"
            domain_spec = {"ColumnTopClass": needed_field}
        elif domains is ContentType:
            needed_field = "weborganizer.content_type"
            domain_spec = {"ColumnTopClass": needed_field}
        elif domains is Language:
            needed_field = "language.label"
            domain_spec = {"ColumnTopClass": needed_field}
        elif isinstance(domains, FieldDescriptor):
            if domains.name == "object.uri":
                domain_spec = "ObjectUri"
            elif domains.name == "source.corpus_id":
                domain_spec = "CorpusId"
            else:
                needed_field = domains.name
                domain_spec = {"ColumnTopClass": needed_field}
        elif isinstance(domains, Mapping):
            domain_spec = {"Assignments": dict(domains)}
        else:
            raise TypeError(f"unsupported domains specification: {domains!r}")

        if needed_field is not None:
            for snap_id in self._snapshot_ids:
                ensure_columns(
                    self._db._engine, snap_id, [needed_field], provider=self._db._enrichment
                )

        sp = Splits() if splits is None else splits
        if not isinstance(sp, Splits):
            raise TypeError("splits must be a Splits instance")
        splits_dict = {
            "train": sp.train,
            "validation": sp.validation,
            "test": sp.test,
            "seed": sp.seed,
        }

        fixed_weights: dict[str, float] | None = None
        regmix_dict: dict[str, object] | None = None
        if isinstance(weights, RegMix):
            low, high = weights.concentration_range
            regmix_dict = {
                "seed": weights.seed,
                "prior_power": weights.prior_power,
                "min_concentration": low,
                "max_concentration": high,
                "concentration_steps": weights.concentration_steps,
                "minimum_weight": weights.minimum_weight,
                "oversample": weights.oversample,
            }
        elif weights is not None:
            fixed_weights = {str(k): float(v) for k, v in weights.items()}

        bounds_dict: dict[str, object] = {
            "lower": dict(bounds.lower or {}) if bounds is not None else {},
            "upper": dict(bounds.upper or {}) if bounds is not None else {},
            "max_epochs": bounds.max_epochs if bounds is not None else None,
            "reference_tokens": bounds.reference_tokens if bounds is not None else None,
        }

        req = {
            "query_id": self.id,
            "domains": domain_spec,
            "fixed_weights": fixed_weights,
            "regmix": regmix_dict,
            "splits": splits_dict,
            "tokens": tokens,
            "packing": {
                "sequence_length": sequence_length,
                "separator": sep,
                "pad_token": pad,
            },
            "bounds": bounds_dict,
            "n_candidates": n_candidates,
            "replacement": replacement,
            "seed": seed,
        }
        raw = cast(
            dict[str, object],
            json.loads(
                self._db._engine.plan_and_pack_mixture_json(
                    json.dumps(req),
                    tokenizer_json=tok_bytes,
                    progress_callback=self._db._progress_callback,
                )
            ),
        )
        return DataMixture(self._db, raw)

    def __repr__(self) -> str:
        return f"Query(id={self.id!r}, output_documents={self.profile().output_documents})"


class Snapshot:
    """Immutable captured corpus snapshot backed by `_premixdb_core`."""

    def __init__(self, db: PremixDB, raw: dict[str, object]) -> None:
        self._db = db
        self._raw = raw
        self.id = cast(str, raw["snapshot_id"])
        self.corpus_id = cast(str, raw["corpus_id"])

    @property
    def status(self) -> ExecutionStatus:
        return ExecutionStatus.COMPLETED

    def wait(self, *, timeout: float | None = None) -> Snapshot:
        del timeout
        return self

    def profile(self) -> SnapshotProfile:
        return SnapshotProfile(
            documents=cast(int, self._raw["doc_count"]),
            bytes=cast(int, self._raw["total_bytes"]),
            characters=cast(int, self._raw["total_chars"]),
        )

    def preview(
        self, *, limit: int = 3, offset: int = 0, max_characters: int = 1024
    ) -> list[dict[str, object]]:
        self._db._require_open()
        limit = _check_uint(limit, "limit", maximum=1000)
        offset = _check_uint(offset, "offset")
        max_characters = _check_uint(max_characters, "max_characters", maximum=1_000_000)
        return cast(
            list[dict[str, object]],
            json.loads(
                self._db._engine.snapshot_preview(
                    self.id, offset=offset, limit=limit, max_characters=max_characters
                )
            ),
        )

    def union(self, *others: Snapshot) -> SnapshotUnion:
        return SnapshotUnion(self._db, (self, *others))

    def query(
        self,
        *,
        steps: SequenceABC[QueryOp] = (),
        decontaminate: Decontaminate | None = None,
    ) -> Query:
        return self._db._execute_query((self.id,), steps=steps, decontaminate=decontaminate)

    def __repr__(self) -> str:
        return f"Snapshot(id={self.id!r}, documents={self.profile().documents})"


class SnapshotUnion:
    """Logical union of multiple snapshots for multi-source queries and mixtures."""

    def __init__(self, db: PremixDB, snapshots: tuple[Snapshot, ...]) -> None:
        self._db = db
        self._snapshots = snapshots

    def query(
        self,
        *,
        steps: SequenceABC[QueryOp] = (),
        decontaminate: Decontaminate | None = None,
    ) -> Query:
        return self._db._execute_query(
            tuple(s.id for s in self._snapshots), steps=steps, decontaminate=decontaminate
        )


class CorpusCollection:
    """Capture or reopen named corpora (`db.Corpus('demo')` / `db.Corpus.list()`)."""

    def __init__(self, db: PremixDB) -> None:
        self._db = db

    def __call__(
        self,
        name: str,
        source: SourceInput | None = None,
        *,
        limit: int | None = None,
        base: Snapshot | None = None,
    ) -> Snapshot:
        self._db._require_open()
        if source is None and limit is not None:
            raise ValueError("limit requires a source")
        if source is None and base is not None:
            raise ValueError("base requires a source")
        if limit is not None:
            _check_uint(limit, "limit")
        if source is None:
            raw_corpus = self._db._engine.get_corpus(name)
            if raw_corpus is None:
                raise ValueError(f"unknown corpus {name!r}; capture with a source first")
            corpus = cast(dict[str, object], json.loads(raw_corpus))
            snap_id = corpus.get("latest_snapshot_id")
            if not isinstance(snap_id, str):
                raise ValueError(f"corpus {name!r} has no captured snapshot")
            return self._db._snapshot(snap_id)

        self._db._require_writable("capture snapshots")
        if base is not None:
            expected_corpus_id = _core.corpus_id(name)
            if base.corpus_id != expected_corpus_id:
                raise ValueError("base snapshot must belong to the same corpus")

        items: list[tuple[str, str]] = []
        if isinstance(source, HuggingFaceSource):
            repo, config, split, rev = source.resolve()
            from datasets import load_dataset

            args = (repo, config) if config is not None else (repo,)
            stream = load_dataset(*args, split=split, revision=rev, streaming=True)
            for idx, row in enumerate(islice(stream, limit)):
                row_map = cast(Mapping[str, object], row)
                text_val = str(row_map[source.text_column])
                key_val = (
                    str(row_map[source.key_column])
                    if source.key_column is not None
                    else f"{repo}/{split}/{idx:08d}"
                )
                items.append((key_val, text_val))
        else:
            for item in islice(source, limit):
                if not isinstance(item, Source):
                    raise TypeError(f"expected Source items, got {type(item).__name__}")
                items.append((item.key, item.text))

        raw_snap = cast(
            dict[str, object],
            json.loads(
                self._db._engine.capture_snapshot(
                    name,
                    items,
                    base_snapshot_id=base.id if base is not None else None,
                    progress_callback=self._db._progress_callback,
                )
            ),
        )
        return Snapshot(self._db, raw_snap)

    def list(self) -> SequenceABC[dict[str, object]]:
        self._db._require_open()
        return cast(SequenceABC[dict[str, object]], json.loads(self._db._engine.list_corpora()))


class PremixDB:
    """Open local Rust-backed storage for reproducible capture, curation, and training mixtures."""

    def __init__(
        self,
        *,
        storage: str | PathLike[str] | None = None,
        read_only: bool | None = None,
        progress: bool | ProgressCallback = True,
        cache_bytes: int = 128 * 1024 * 1024,
        enrichment: EnrichmentProvider | None = None,
    ) -> None:
        del cache_bytes  # Rust mmap + OS page cache manages memory directly.
        resolved = (
            storage
            if storage is not None
            else os.environ.get(
                "PREMIXDB_STORAGE",
                str(Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "premixdb"),
            )
        )
        storage_str = fspath(resolved)
        if urlsplit(storage_str).scheme:
            raise ValueError("storage must be a local filesystem path")
        ro = False if read_only is None else read_only
        if type(ro) is not bool:
            raise TypeError("read_only must be boolean")
        progress_cb: ProgressCallback | None
        if type(progress) is bool:
            progress_enabled = progress
            progress_cb = None
        elif callable(progress):
            progress_enabled = True
            progress_cb = progress
        else:
            raise TypeError("progress must be boolean or callable")

        self._storage = storage_str
        self._read_only = ro
        self._progress = progress_enabled
        self._progress_callback: ProgressCallback | None = progress_cb
        self._closed = False
        self._enrichment = enrichment
        self._engine = _core.Engine(storage_str, read_only=ro)
        self.Corpus = CorpusCollection(self)

    @property
    def version(self) -> str:
        from premixdb.version import __version__

        return __version__

    @property
    def engine_version(self) -> str:
        return self._engine.engine_version

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> PremixDB:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise ValueError("PremixDB is closed")

    def _require_writable(self, action: str = "execute recipes") -> None:
        self._require_open()
        if self._read_only:
            raise PermissionError(f"read-only session: reopen with read_only=False to {action}")

    def _snapshot(self, snapshot_id: str) -> Snapshot:
        self._require_open()
        raw = cast(dict[str, object], json.loads(self._engine.get_snapshot(snapshot_id)))
        return Snapshot(self, raw)

    def _query(self, query_id: str) -> Query:
        self._require_open()
        raw = cast(dict[str, object], json.loads(self._engine.load_query_json(query_id)))
        snap_ids = tuple(cast(list[str], raw["snapshot_ids"]))
        return Query(self, snap_ids, raw)

    def _dataset(self, dataset_id: str) -> Dataset:
        self._require_open()
        # Validate dataset exists in catalog.
        self._engine.dataset_metadata_json(dataset_id)
        return Dataset(self, dataset_id)

    def _execute_query(
        self,
        snapshot_ids: tuple[str, ...],
        *,
        steps: SequenceABC[QueryOp] = (),
        decontaminate: Decontaminate | None = None,
    ) -> Query:
        self._require_open()
        plan_steps: list[dict[str, object]] = []
        needed_fields: list[str] = []
        for step in steps:
            if not isinstance(step, QueryOp):
                raise TypeError(f"expected query step from where/dedupe/..., got {step!r}")
            plan_steps.append(step.payload)
            needed_fields.extend(step.required_fields)

        if not self._read_only:
            for snap_id in snapshot_ids:
                ensure_columns(self._engine, snap_id, needed_fields, provider=self._enrichment)

        decontam_spec: dict[str, object] | None = None
        if decontaminate is not None:
            if not isinstance(decontaminate, Decontaminate):
                raise TypeError("decontaminate must be a Decontaminate instance")
            ref = decontaminate.reference
            if isinstance(ref, Snapshot):
                ref_id = ref.id
            elif isinstance(ref, str):
                ref_id = ref
            else:
                raise TypeError("Decontaminate reference must be a Snapshot or snapshot ID string")
            algo: object = (
                "Document"
                if decontaminate.algorithm == "document"
                else "Line"
                if decontaminate.algorithm == "line"
                else {"WordNgram": decontaminate.n}
            )
            gran_str = (
                decontaminate.granularity.value
                if isinstance(decontaminate.granularity, RemovalUnit)
                else decontaminate.granularity
            )
            decontam_spec = {
                "reference_snapshot_id": ref_id,
                "algorithm": algo,
                "granularity": "Span" if gran_str == "span" else "Document",
            }

        plan = {
            "snapshot_ids": list(snapshot_ids),
            "steps": plan_steps,
            "decontaminate": decontam_spec,
        }
        raw = cast(
            dict[str, object],
            json.loads(
                self._engine.execute_query_json(
                    json.dumps(plan),
                    progress_callback=self._progress_callback,
                )
            ),
        )
        return Query(self, snapshot_ids, raw)
