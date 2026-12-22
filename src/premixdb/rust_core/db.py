"""End-to-end Rust-backed vertical slice implementing PremixDB's README API contract."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike, fspath
from pathlib import Path
from types import TracebackType
from typing import Literal, cast, overload

import _premixdb_core as _core
from premixdb.engine.mixing import Bounds, RegMix, Tokens
from premixdb.engine.policies import ByteTokenizer as BytePolicy
from premixdb.engine.policies import Concat as ConcatPolicy
from premixdb.engine.sources import Source
from premixdb.fields import ContentType, Language, Topic
from premixdb.rust_core.enrichment import (
    EnrichmentCallback,
    ensure_columns,
    packaged_gpt2_tokenizer_bytes,
)
from premixdb.rust_core.torch import RustStreamingDataset, RustTorchDataset
from premixdb.v1 import data_mixture_pb2 as mix_pb
from premixdb.v1 import query_pb2 as q

_OP_NAMES: dict[int, str] = {
    q.Comparison.OPERATOR_EQ: "Eq",
    q.Comparison.OPERATOR_NE: "Ne",
    q.Comparison.OPERATOR_LT: "Lt",
    q.Comparison.OPERATOR_LE: "Le",
    q.Comparison.OPERATOR_GT: "Gt",
    q.Comparison.OPERATOR_GE: "Ge",
}

_INTRINSIC_FIELD_NAMES: dict[int, str] = {
    q.FIELD_TEXT_BYTES: "text.bytes",
    q.FIELD_TEXT_CHARACTERS: "text.characters",
    q.FIELD_OBJECT_URI: "object.uri",
    q.FIELD_SOURCE_CORPUS_ID: "source.corpus_id",
    q.FIELD_QUALITY_WRITING_STYLE: "quality.writing_style",
    q.FIELD_QUALITY_REQUIRED_EXPERTISE: "quality.required_expertise",
    q.FIELD_QUALITY_FACTS_AND_TRIVIA: "quality.facts_and_trivia",
    q.FIELD_QUALITY_EDUCATIONAL_VALUE: "quality.educational_value",
    q.FIELD_WEBORGANIZER_TOPIC: "weborganizer.topic",
    q.FIELD_WEBORGANIZER_CONTENT_TYPE: "weborganizer.content_type",
    q.FIELD_LANGUAGE_LABEL: "language.label",
    q.FIELD_LANGUAGE_EN: "language.en",
    q.FIELD_LANGUAGE_FR: "language.fr",
    q.FIELD_DATATROVE_LENGTH: "datatrove.length",
    q.FIELD_DATATROVE_WHITE_SPACE_RATIO: "datatrove.white_space_ratio",
    q.FIELD_DATATROVE_NON_ALPHA_DIGIT_RATIO: "datatrove.non_alpha_digit_ratio",
    q.FIELD_DATATROVE_DIGIT_RATIO: "datatrove.digit_ratio",
    q.FIELD_DATATROVE_UPPERCASE_RATIO: "datatrove.uppercase_ratio",
    q.FIELD_DATATROVE_ELIPSIS_RATIO: "datatrove.elipsis_ratio",
    q.FIELD_DATATROVE_PUNCTUATION_RATIO: "datatrove.punctuation_ratio",
    q.FIELD_DATATROVE_N_WORDS: "datatrove.n_words",
    q.FIELD_DATATROVE_AVG_WORD_LENGTH: "datatrove.avg_word_length",
    q.FIELD_DATATROVE_AVG_WORDS_PER_LINE: "datatrove.avg_words_per_line",
    q.FIELD_DATATROVE_SHORT_WORD_RATIO_3: "datatrove.short_word_ratio_3",
    q.FIELD_DATATROVE_LONG_WORD_RATIO_7: "datatrove.long_word_ratio_7",
    q.FIELD_DATATROVE_TYPE_TOKEN_RATIO: "datatrove.type_token_ratio",
    q.FIELD_DATATROVE_UPPERCASE_WORD_RATIO: "datatrove.uppercase_word_ratio",
    q.FIELD_DATATROVE_CAPITALIZED_WORD_RATIO: "datatrove.capitalized_word_ratio",
    q.FIELD_DATATROVE_STOP_WORD_RATIO: "datatrove.stop_word_ratio",
    q.FIELD_EMBEDDING_HARRIER: "embedding.harrier",
}


def _intrinsic_name(field_enum: int) -> str:
    if field_enum in _INTRINSIC_FIELD_NAMES:
        return _INTRINSIC_FIELD_NAMES[field_enum]
    name = str(q.IntrinsicField.Name(field_enum))
    if name.startswith("FIELD_LANGUAGE_"):
        return "language." + name.removeprefix("FIELD_LANGUAGE_").lower()
    raise ValueError(f"unsupported field enum {field_enum} ({name})")


@dataclass(frozen=True)
class SnapshotProfile:
    documents: int
    bytes: int
    characters: int


@dataclass(frozen=True)
class QueryProfile:
    input_documents: int
    output_documents: int
    output_bytes: int
    output_characters: int
    steps: list[dict[str, object]]
    field_summaries: dict[str, dict[str, object]]


@dataclass(frozen=True)
class PackingProfile:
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
class MixProfile:
    domain_tokens: dict[str, int]
    population_tokens: int
    tokens: int
    pass_through: bool
    candidates: list[dict[str, object]]


def _parse_packing_profile(raw: dict[str, object]) -> PackingProfile:
    docs_per_seq_raw = cast(dict[str, int], raw.get("documents_per_sequence", {}))
    return PackingProfile(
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


def _translate_step(step: q.Operation) -> tuple[dict[str, object], list[str]]:
    kind = step.WhichOneof("kind")
    if kind == "where":
        comp = step.where
        field_name = _intrinsic_name(comp.field)
        op = _OP_NAMES[comp.operator]
        val_kind = comp.WhichOneof("value")
        if val_kind == "count":
            scalar: dict[str, object] = {"Uint": comp.count}
        elif val_kind == "text":
            scalar = {"Text": comp.text}
        else:
            raise ValueError("where predicate missing comparison value")
        return (
            {
                "Filter": {
                    "expr": {"field": field_name, "op": op, "value": scalar},
                    "projection": "Identity",
                }
            },
            [field_name],
        )
    if kind == "field_where":
        fc = step.field_where
        field_name = _intrinsic_name(fc.field)
        op = _OP_NAMES[fc.operator]
        val_kind = fc.WhichOneof("value")
        if val_kind == "integer":
            scalar = {"Int": fc.integer}
        elif val_kind == "number":
            scalar = {"Float": fc.number}
        elif val_kind == "text":
            scalar = {"Text": fc.text}
        elif val_kind == "boolean":
            scalar = {"Bool": fc.boolean}
        else:
            raise ValueError("field_where predicate missing comparison value")
        proj: object = "Identity"
        if fc.projection == q.FieldComparison.TOP_CLASS:
            proj = "TopClass"
        elif fc.projection == q.FieldComparison.CLASS_PROBABILITY:
            proj = {"ClassProbability": fc.class_name}
        elif fc.HasField("component"):
            proj = {"Component": fc.component}
        return (
            {
                "Filter": {
                    "expr": {"field": field_name, "op": op, "value": scalar},
                    "projection": proj,
                }
            },
            [field_name],
        )
    if kind == "document_ids":
        ids = [raw.hex() for raw in step.document_ids.ids]
        return {"DocumentIds": {"ids": ids}}, []
    if kind == "dedupe":
        dedupe_op = step.dedupe
        orders: list[dict[str, object]] = []
        needed: list[str] = []
        for order in dedupe_op.order_by:
            if order.HasField("selector"):
                fname = _intrinsic_name(order.selector.field)
            else:
                fname = _intrinsic_name(order.field)
            needed.append(fname)
            orders.append(
                {
                    "field": fname,
                    "descending": order.direction == q.OrderBy.DIRECTION_DESC,
                }
            )
        line_level = dedupe_op.algorithm == q.Dedupe.ALGORITHM_EXACT_LINE
        return (
            {
                "ExactDedupe": {
                    "order_by": orders,
                    "line_level": line_level,
                    "span_mode": False,
                }
            },
            needed,
        )
    if kind == "indexed_dedupe":
        idx_op = step.indexed_dedupe
        orders = []
        needed = []
        for order in idx_op.order_by:
            fname = (
                _intrinsic_name(order.selector.field)
                if order.HasField("selector")
                else _intrinsic_name(order.field)
            )
            needed.append(fname)
            orders.append(
                {
                    "field": fname,
                    "descending": order.direction == q.OrderBy.DIRECTION_DESC,
                }
            )
        return (
            {
                "IndexedDedupe": {
                    "index_name": idx_op.index_name,
                    "threshold": idx_op.threshold if idx_op.HasField("threshold") else None,
                    "order_by": orders,
                }
            },
            needed,
        )
    if kind == "similarity_dedupe":
        sim_op = step.similarity_dedupe
        orders = []
        needed = []
        for order in sim_op.order_by:
            fname = (
                _intrinsic_name(order.selector.field)
                if order.HasField("selector")
                else _intrinsic_name(order.field)
            )
            needed.append(fname)
            orders.append(
                {
                    "field": fname,
                    "descending": order.direction == q.OrderBy.DIRECTION_DESC,
                }
            )
        algo = "cosine" if sim_op.algorithm == q.SimilarityDedupe.COSINE else "jaccard"
        emb_field: str | None = None
        if algo == "cosine" and sim_op.HasField("embedding"):
            emb_field = _intrinsic_name(sim_op.embedding.field)
            needed.append(emb_field)
        return (
            {
                "SimilarityDedupe": {
                    "algorithm": algo,
                    "threshold": sim_op.threshold,
                    "n": sim_op.n or 5,
                    "embedding_field": emb_field,
                    "order_by": orders,
                }
            },
            needed,
        )
    raise NotImplementedError(f"unsupported query step {kind!r}")


class RustDatasetSplit:
    """Split view (`train`, `validation`, `test`) backed by Rust mmap shards."""

    def __init__(self, parent: RustDataset, name: str) -> None:
        if name not in ("train", "validation", "test"):
            raise ValueError("split name must be train, validation, or test")
        self._parent = parent
        self._name = name

    @property
    def id(self) -> str:
        return _core.blake3_hex(f"split/{self._parent.id}/{self._name}".encode())

    def profile(self) -> PackingProfile:
        meta = self._parent._metadata()
        split_profiles = cast(dict[str, dict[str, object]], meta["split_profiles"])
        return _parse_packing_profile(split_profiles[self._name])

    def _window(self) -> tuple[int, int]:
        meta = self._parent._metadata()
        ranges = cast(dict[str, dict[str, int]], meta["split_ranges"])
        r = ranges[self._name]
        return r["start"], r["stop"]

    def __len__(self) -> int:
        start, stop = self._window()
        return stop - start

    @overload
    def torch(
        self,
        *,
        streaming: Literal[False] = False,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> RustTorchDataset: ...
    @overload
    def torch(
        self,
        *,
        streaming: Literal[True],
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> RustStreamingDataset: ...
    def torch(
        self,
        *,
        streaming: bool = False,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> RustTorchDataset | RustStreamingDataset:
        window = self._window()
        if streaming:
            return RustStreamingDataset(
                self._parent._db.storage,
                self._parent.id,
                window=window,
                seed=seed,
                epoch=epoch,
                rank=rank,
                world_size=world_size,
            )
        return RustTorchDataset(self._parent._db.storage, self._parent.id, window=window)


class RustDataset:
    """Packed dataset backed directly by `_premixdb_core` shards."""

    def __init__(self, db: RustPremixDB, dataset_id: str) -> None:
        self._db = db
        self.id = dataset_id

    def _metadata(self) -> dict[str, object]:
        return cast(dict[str, object], json.loads(self._db._engine.dataset_metadata_json(self.id)))

    def profile(self) -> PackingProfile:
        meta = self._metadata()
        return _parse_packing_profile(cast(dict[str, object], meta["total_profile"]))

    @property
    def train(self) -> RustDatasetSplit:
        return RustDatasetSplit(self, "train")

    @property
    def validation(self) -> RustDatasetSplit:
        return RustDatasetSplit(self, "validation")

    @property
    def test(self) -> RustDatasetSplit:
        return RustDatasetSplit(self, "test")

    def __len__(self) -> int:
        return self.profile().sequences

    @overload
    def torch(
        self,
        *,
        streaming: Literal[False] = False,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> RustTorchDataset: ...
    @overload
    def torch(
        self,
        *,
        streaming: Literal[True],
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> RustStreamingDataset: ...
    def torch(
        self,
        *,
        streaming: bool = False,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> RustTorchDataset | RustStreamingDataset:
        if streaming:
            return RustStreamingDataset(
                self._db.storage,
                self.id,
                seed=seed,
                epoch=epoch,
                rank=rank,
                world_size=world_size,
            )
        return RustTorchDataset(self._db.storage, self.id)


class RustDataMixture:
    """Ordered collection of packed Rust datasets from `.mix(...)`."""

    def __init__(
        self, db: RustPremixDB, raw: dict[str, object], indices: Sequence[int] | None = None
    ) -> None:
        self._db = db
        self._raw = raw
        self.id = cast(str, raw["mix_id"])
        candidates = cast(list[dict[str, object]], raw["candidates"])
        self._indices = tuple(range(len(candidates))) if indices is None else tuple(indices)

    @property
    def weights(self) -> list[dict[str, float]]:
        candidates = cast(list[dict[str, object]], self._raw["candidates"])
        return [dict(cast(Mapping[str, float], candidates[i]["weights"])) for i in self._indices]

    def profile(self) -> MixProfile:
        candidates = cast(list[dict[str, object]], self._raw["candidates"])
        return MixProfile(
            domain_tokens=cast(
                dict[str, int],
                self._raw["domain_tokens" if "domain_tokens" in self._raw else "domain_inventory"],
            ),
            population_tokens=cast(int, self._raw["population_tokens"]),
            tokens=cast(int, self._raw["tokens"]),
            pass_through=cast(bool, self._raw["pass_through"]),
            candidates=[candidates[i] for i in self._indices],
        )

    def __len__(self) -> int:
        return len(self._indices)

    @overload
    def __getitem__(self, index: int) -> RustDataset: ...
    @overload
    def __getitem__(self, index: slice) -> RustDataMixture: ...
    def __getitem__(self, index: int | slice) -> RustDataset | RustDataMixture:
        if isinstance(index, slice):
            return RustDataMixture(self._db, self._raw, self._indices[index])
        candidates = cast(list[dict[str, object]], self._raw["candidates"])
        cand = candidates[self._indices[index]]
        return RustDataset(self._db, cast(str, cand["dataset_id"]))

    def __iter__(self) -> Iterator[RustDataset]:
        for i in range(len(self)):
            yield self[i]


class RustQuery:
    """Materialized columnar Rust query handle."""

    def __init__(
        self,
        db: RustPremixDB,
        snapshot_ids: tuple[str, ...],
        raw: dict[str, object],
    ) -> None:
        self._db = db
        self._snapshot_ids = snapshot_ids
        self._raw = raw
        self.id = cast(str, raw["query_id"])

    def profile(self) -> QueryProfile:
        p_raw = cast(dict[str, object], self._raw["profile"])
        return QueryProfile(
            input_documents=cast(int, p_raw["input_documents"]),
            output_documents=cast(int, p_raw["output_documents"]),
            output_bytes=cast(int, p_raw["output_bytes"]),
            output_characters=cast(int, p_raw["output_characters"]),
            steps=cast(list[dict[str, object]], p_raw["steps"]),
            field_summaries=cast(dict[str, dict[str, object]], p_raw["field_summaries"]),
        )

    def preview(
        self, *, limit: int = 3, offset: int = 0, max_characters: int = 1024
    ) -> list[dict[str, object]]:
        return cast(
            list[dict[str, object]],
            json.loads(
                self._db._engine.query_preview(
                    self.id, offset=offset, limit=limit, max_characters=max_characters
                )
            ),
        )

    def mix(
        self,
        *,
        domains: object | None = None,
        weights: Mapping[str, float] | RegMix | None = None,
        splits: mix_pb.Splits | None = None,
        size: Tokens | None = None,
        tokens: int | None = None,
        tokenizer: mix_pb.Tokenizer | BytePolicy | None = None,
        sequence_length: int = 2048,
        packing: mix_pb.Packing | ConcatPolicy | None = None,
        bounds: Bounds | None = None,
        n_candidates: int = 1,
        replacement: bool = False,
        seed: int = 0,
    ) -> RustDataMixture:
        if size is not None:
            tokens = size.count if tokens is None else tokens
            if tokenizer is None and size.tokenizer is not None:
                tokenizer = size.tokenizer

        # Resolve tokenizer (defaults to bundled GPT-2, matching README contract).
        tok_bytes: bytes | None
        default_eos: int | None
        if tokenizer is None:
            tok_bytes = packaged_gpt2_tokenizer_bytes()
            default_eos = self._db._engine.token_to_id("<|endoftext|>", tok_bytes)
        elif isinstance(tokenizer, BytePolicy) or (
            isinstance(tokenizer, mix_pb.Tokenizer) and tokenizer.WhichOneof("kind") == "byte"
        ):
            tok_bytes = None
            default_eos = 256
        elif (
            isinstance(tokenizer, mix_pb.Tokenizer)
            and tokenizer.WhichOneof("kind") == "hugging_face"
        ):
            tok_bytes = tokenizer.hugging_face.json
            default_eos = self._db._engine.token_to_id("<|endoftext|>", tok_bytes)
        else:
            raise TypeError(f"unsupported tokenizer: {tokenizer!r}")

        # Resolve packing spec.
        if packing is None:
            sep = default_eos
            pad = default_eos if tok_bytes is not None else 257
        elif isinstance(packing, ConcatPolicy):
            sep = packing.separator
            pad = None if packing.drop_remainder else packing.pad_token
        elif isinstance(packing, mix_pb.Packing):
            c = packing.concat
            sep = c.separator_token_id if c.HasField("separator_token_id") else None
            pad = (
                None
                if c.drop_remainder
                else (c.pad_token_id if c.HasField("pad_token_id") else None)
            )
        else:
            raise TypeError(f"unsupported packing: {packing!r}")

        # Resolve domains and ensure any required enrichment column is materialized.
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
        elif isinstance(domains, Mapping):
            domain_spec = {"Assignments": dict(domains)}
        else:
            raise ValueError(f"unsupported domains specification: {domains!r}")

        if needed_field is not None:
            for snap_id in self._snapshot_ids:
                ensure_columns(
                    self._db._engine, snap_id, [needed_field], provider=self._db._enrichment
                )

        # Resolve splits.
        if splits is None:
            splits_dict = {"train": 0.8, "validation": 0.1, "test": 0.1, "seed": 0}
        else:
            splits_dict = {
                "train": splits.train,
                "validation": splits.validation,
                "test": splits.test,
                "seed": int(splits.seed),
            }

        # Resolve weights / RegMix.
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

        # Resolve bounds.
        bounds_dict: dict[str, object] = {
            "lower": {},
            "upper": {},
            "max_epochs": None,
            "reference_tokens": None,
        }
        if bounds is not None:
            bp = bounds._to_proto()
            bounds_dict = {
                "lower": dict(bp.lower),
                "upper": dict(bp.upper),
                "max_epochs": bp.max_epochs if bp.HasField("max_epochs") else None,
                "reference_tokens": bp.reference_tokens
                if bp.HasField("reference_tokens")
                else None,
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
                    json.dumps(req), tokenizer_json=tok_bytes
                )
            ),
        )
        return RustDataMixture(self._db, raw)


class RustSnapshot:
    """Immutable snapshot handle backed by `_premixdb_core`."""

    def __init__(self, db: RustPremixDB, raw: dict[str, object]) -> None:
        self._db = db
        self._raw = raw
        self.id = cast(str, raw["snapshot_id"])
        self.corpus_id = cast(str, raw["corpus_id"])

    def profile(self) -> SnapshotProfile:
        return SnapshotProfile(
            documents=cast(int, self._raw["doc_count"]),
            bytes=cast(int, self._raw["total_bytes"]),
            characters=cast(int, self._raw["total_chars"]),
        )

    def preview(
        self, *, limit: int = 3, offset: int = 0, max_characters: int = 1024
    ) -> list[dict[str, object]]:
        return cast(
            list[dict[str, object]],
            json.loads(
                self._db._engine.snapshot_preview(
                    self.id, offset=offset, limit=limit, max_characters=max_characters
                )
            ),
        )

    def union(self, *others: RustSnapshot) -> RustSnapshotUnion:
        return RustSnapshotUnion(self._db, (self, *others))

    def query(
        self,
        *,
        steps: Sequence[q.Operation] = (),
        decontaminate: object | None = None,
    ) -> RustQuery:
        return self._db._run_query((self.id,), steps=steps, decontaminate=decontaminate)


class RustSnapshotUnion:
    def __init__(self, db: RustPremixDB, snapshots: tuple[RustSnapshot, ...]) -> None:
        self._db = db
        self._snapshots = snapshots

    def query(
        self,
        *,
        steps: Sequence[q.Operation] = (),
        decontaminate: object | None = None,
    ) -> RustQuery:
        return self._db._run_query(
            tuple(s.id for s in self._snapshots), steps=steps, decontaminate=decontaminate
        )


class RustCorpusCollection:
    def __init__(self, db: RustPremixDB) -> None:
        self._db = db

    def __call__(
        self,
        name: str,
        source: Iterable[Source] | None = None,
        *,
        limit: int | None = None,
        base: RustSnapshot | None = None,
    ) -> RustSnapshot:
        if source is None:
            raw_corpus = self._db._engine.get_corpus(name)
            if raw_corpus is None:
                raise ValueError(f"unknown corpus {name!r}; capture with a source first")
            corpus = cast(dict[str, object], json.loads(raw_corpus))
            snap_id = corpus.get("latest_snapshot_id")
            if not isinstance(snap_id, str):
                raise ValueError(f"corpus {name!r} has no captured snapshot")
            raw_snap = cast(dict[str, object], json.loads(self._db._engine.get_snapshot(snap_id)))
            return RustSnapshot(self._db, raw_snap)

        items: list[tuple[str, str]] = []
        for idx, item in enumerate(source):
            if limit is not None and idx >= limit:
                break
            items.append((item.key, item.text))
        raw_snap = cast(
            dict[str, object],
            json.loads(
                self._db._engine.capture_snapshot(
                    name,
                    items,
                    base_snapshot_id=base.id if base is not None else None,
                )
            ),
        )
        return RustSnapshot(self._db, raw_snap)

    def list(self) -> Sequence[dict[str, object]]:
        return cast(Sequence[dict[str, object]], json.loads(self._db._engine.list_corpora()))


class RustPremixDB:
    """Thin Python UX over `_premixdb_core.Engine` implementing the Phase 2 vertical slice."""

    def __init__(
        self,
        *,
        storage: str | PathLike[str],
        read_only: bool = False,
        enrichment: EnrichmentCallback | None = None,
    ) -> None:
        self.storage = fspath(storage)
        self.read_only = read_only
        self._enrichment = enrichment
        self._engine = _core.Engine(self.storage, read_only=read_only)
        self.Corpus = RustCorpusCollection(self)

    @property
    def engine_version(self) -> str:
        return self._engine.engine_version

    def close(self) -> None:
        return None

    def __enter__(self) -> RustPremixDB:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _run_query(
        self,
        snapshot_ids: tuple[str, ...],
        *,
        steps: Sequence[q.Operation] = (),
        decontaminate: object | None = None,
    ) -> RustQuery:
        translated_steps: list[dict[str, object]] = []
        needed_fields: list[str] = []
        for step in steps:
            t_step, fields = _translate_step(step)
            translated_steps.append(t_step)
            needed_fields.extend(fields)

        for snap_id in snapshot_ids:
            ensure_columns(self._engine, snap_id, needed_fields, provider=self._enrichment)

        decontam_spec: dict[str, object] | None = None
        if decontaminate is not None:
            if isinstance(decontaminate, RustDecontaminate):
                ref_id = decontaminate.reference.id
                algo: object = (
                    "Document"
                    if decontaminate.algorithm == "document"
                    else "Line"
                    if decontaminate.algorithm == "line"
                    else {"WordNgram": decontaminate.n}
                )
                gran = "Span" if decontaminate.granularity == "span" else "Document"
                decontam_spec = {
                    "reference_snapshot_id": ref_id,
                    "algorithm": algo,
                    "granularity": gran,
                }
            elif isinstance(decontaminate, q.Decontaminate):
                ref_id = decontaminate.snapshot_ids[0].hex()
                algo = (
                    "Document"
                    if decontaminate.algorithm == q.Decontaminate.ALGORITHM_EXACT_DOCUMENT
                    else "Line"
                    if decontaminate.algorithm == q.Decontaminate.ALGORITHM_EXACT_LINE
                    else {"WordNgram": decontaminate.n or 13}
                )
                gran = "Span" if decontaminate.granularity == q.Decontaminate.SPAN else "Document"
                decontam_spec = {
                    "reference_snapshot_id": ref_id,
                    "algorithm": algo,
                    "granularity": gran,
                }
            else:
                raise TypeError(f"unsupported decontaminate policy: {decontaminate!r}")

        plan = {
            "snapshot_ids": list(snapshot_ids),
            "steps": translated_steps,
            "decontaminate": decontam_spec,
        }
        raw = cast(dict[str, object], json.loads(self._engine.execute_query_json(json.dumps(plan))))
        return RustQuery(self, snapshot_ids, raw)


@dataclass(frozen=True)
class RustDecontaminate:
    """Decontamination policy referencing a `RustSnapshot`."""

    reference: RustSnapshot
    algorithm: Literal["ngram", "document", "line"] = "ngram"
    n: int = 13
    granularity: Literal["document", "span"] = "document"


def read_jsonl(
    path: str | PathLike[str],
    *,
    text_column: str = "text",
    key_column: str | None = None,
    limit: int | None = None,
) -> list[Source]:
    return list(
        Source.read_jsonl(Path(path), text_column=text_column, key_column=key_column, limit=limit)
    )
