"""Declarative expressions, data-driven field descriptors, and immutable recipe policies."""

from __future__ import annotations

import builtins
import gzip
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from os import PathLike
from pathlib import Path
from typing import Literal, Self


class ExecutionError(RuntimeError):
    """Raised when a recipe execution fails."""


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"


class Topic(str, Enum):
    ADULT = "Adult"
    ART_AND_DESIGN = "Art & Design"
    SOFTWARE_DEV = "Software Dev."
    CRIME_AND_LAW = "Crime & Law"
    EDUCATION_AND_JOBS = "Education & Jobs"
    HARDWARE = "Hardware"
    ENTERTAINMENT = "Entertainment"
    SOCIAL_LIFE = "Social Life"
    FASHION_AND_BEAUTY = "Fashion & Beauty"
    FINANCE_AND_BUSINESS = "Finance & Business"
    FOOD_AND_DINING = "Food & Dining"
    GAMES = "Games"
    HEALTH = "Health"
    HISTORY = "History"
    HOME_AND_HOBBIES = "Home & Hobbies"
    INDUSTRIAL = "Industrial"
    LITERATURE = "Literature"
    POLITICS = "Politics"
    RELIGION = "Religion"
    SCIENCE_AND_TECH = "Science & Tech."
    SOFTWARE = "Software"
    SPORTS_AND_FITNESS = "Sports & Fitness"
    TRANSPORTATION = "Transportation"
    TRAVEL = "Travel"


class ContentType(str, Enum):
    ACADEMIC_WRITING = "Academic Writing"
    CONTENT_LISTING = "Content Listing"
    CREATIVE_WRITING = "Creative Writing"
    CUSTOMER_SUPPORT = "Customer Support"
    COMMENT_SECTION = "Comment Section"
    FAQ = "FAQ"
    TRUNCATED = "Truncated"
    KNOWLEDGE_ARTICLE = "Knowledge Article"
    LEGAL_NOTICES = "Legal Notices"
    LISTICLE = "Listicle"
    NEWS_ARTICLE = "News Article"
    NONFICTION_WRITING = "Nonfiction Writing"
    ABOUT_ORG = "About (Org.)"
    NEWS_ORG = "News (Org.)"
    ABOUT_PERS = "About (Pers.)"
    PERSONAL_BLOG = "Personal Blog"
    PRODUCT_PAGE = "Product Page"
    Q_AND_A_FORUM = "Q&A Forum"
    SPAM_ADS = "Spam / Ads"
    STRUCTURED_DATA = "Structured Data"
    DOCUMENTATION = "Documentation"
    AUDIO_TRANSCRIPT = "Audio Transcript"
    TUTORIAL = "Tutorial"
    USER_REVIEW = "User Review"


class Quality(str, Enum):
    WRITING_STYLE = "writing_style"
    REQUIRED_EXPERTISE = "required_expertise"
    FACTS_AND_TRIVIA = "facts_and_trivia"
    EDUCATIONAL_VALUE = "educational_value"


class DataTroveMetric(str, Enum):
    LENGTH = "length"
    WHITE_SPACE_RATIO = "white_space_ratio"
    NON_ALPHA_DIGIT_RATIO = "non_alpha_digit_ratio"
    DIGIT_RATIO = "digit_ratio"
    UPPERCASE_RATIO = "uppercase_ratio"
    ELIPSIS_RATIO = "elipsis_ratio"
    PUNCTUATION_RATIO = "punctuation_ratio"
    N_WORDS = "n_words"
    AVG_WORD_LENGTH = "avg_word_length"
    AVG_WORDS_PER_LINE = "avg_words_per_line"
    SHORT_WORD_RATIO_3 = "short_word_ratio_3"
    LONG_WORD_RATIO_7 = "long_word_ratio_7"
    TYPE_TOKEN_RATIO = "type_token_ratio"
    UPPERCASE_WORD_RATIO = "uppercase_word_ratio"
    CAPITALIZED_WORD_RATIO = "capitalized_word_ratio"
    STOP_WORD_RATIO = "stop_word_ratio"


class EmbeddingModel(str, Enum):
    HARRIER = "harrier"


class DedupeIndex(str, Enum):
    EXACT_DOCUMENT = "dupekit.exact_candidates"
    MINHASH_LSH = "dupekit.lsh"


class Language:
    """Domain marker for language-label stratification (`domains=p.Language`)."""


class RemovalUnit(str, Enum):
    DOCUMENT = "document"
    SPAN = "span"


class DedupeAlgorithm(str, Enum):
    EXACT_DOCUMENT = "document"
    EXACT_LINE = "line"


# ---- Data-driven Field Descriptors & Expressions ----


@dataclass(frozen=True)
class OrderSpec:
    field: str
    descending: bool = False


@dataclass(frozen=True)
class FilterPredicate:
    field: str
    op: Literal["Eq", "Ne", "Lt", "Le", "Gt", "Ge"]
    value: int | float | str | bool
    projection: builtins.object = "Identity"


@dataclass(frozen=True)
class DocumentIdPredicate:
    ids: tuple[str, ...]


@dataclass(frozen=True)
class QueryOp:
    kind: Literal["filter", "document_ids", "dedupe", "indexed_dedupe", "similarity_dedupe"]
    payload: dict[str, builtins.object]
    required_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class FieldDescriptor:
    name: str
    projection: builtins.object = "Identity"

    def _cmp(
        self, op: Literal["Eq", "Ne", "Lt", "Le", "Gt", "Ge"], other: builtins.object
    ) -> FilterPredicate:
        val: int | float | str | bool
        if isinstance(other, Enum):
            val = str(other.value)
        elif isinstance(other, (bool, int, float, str)):
            if isinstance(other, float) and not math.isfinite(other):
                raise ValueError("comparison value must be finite")
            val = other
        else:
            raise TypeError(f"unsupported comparison value: {other!r}")
        return FilterPredicate(self.name, op, val, self.projection)

    def __eq__(self, other: builtins.object) -> FilterPredicate:  # type: ignore[override]  # ty: ignore[invalid-method-override]
        return self._cmp("Eq", other)

    def __ne__(self, other: builtins.object) -> FilterPredicate:  # type: ignore[override]  # ty: ignore[invalid-method-override]
        return self._cmp("Ne", other)

    def __lt__(self, other: builtins.object) -> FilterPredicate:
        return self._cmp("Lt", other)

    def __le__(self, other: builtins.object) -> FilterPredicate:
        return self._cmp("Le", other)

    def __gt__(self, other: builtins.object) -> FilterPredicate:
        return self._cmp("Gt", other)

    def __ge__(self, other: builtins.object) -> FilterPredicate:
        return self._cmp("Ge", other)

    def asc(self) -> OrderSpec:
        return OrderSpec(self.name, descending=False)

    def desc(self) -> OrderSpec:
        return OrderSpec(self.name, descending=True)


class _TextNamespace:
    bytes = FieldDescriptor("text.bytes")
    characters = FieldDescriptor("text.characters")


class _ObjectNamespace:
    uri = FieldDescriptor("object.uri")


class _DocumentIdNamespace:
    def is_in(self, ids: Iterable[str]) -> DocumentIdPredicate:
        if isinstance(ids, (str, bytes)):
            raise TypeError("document_id.is_in expects an iterable of document IDs, not a string")
        normalized = tuple(sorted(set(ids)))
        for item in normalized:
            if not isinstance(item, str) or len(item) != 64:
                raise ValueError(f"invalid document ID: {item!r}")
        return DocumentIdPredicate(normalized)


class _QualityNamespace:
    writing_style = FieldDescriptor("quality.writing_style")
    required_expertise = FieldDescriptor("quality.required_expertise")
    facts_and_trivia = FieldDescriptor("quality.facts_and_trivia")
    educational_value = FieldDescriptor("quality.educational_value")

    def __getitem__(self, dim: Quality | str) -> FieldDescriptor:
        key = dim.value if isinstance(dim, Quality) else dim
        return FieldDescriptor(f"quality.{key}")


class _DataTroveNamespace:
    length = FieldDescriptor("datatrove.length")
    white_space_ratio = FieldDescriptor("datatrove.white_space_ratio")
    non_alpha_digit_ratio = FieldDescriptor("datatrove.non_alpha_digit_ratio")
    digit_ratio = FieldDescriptor("datatrove.digit_ratio")
    uppercase_ratio = FieldDescriptor("datatrove.uppercase_ratio")
    elipsis_ratio = FieldDescriptor("datatrove.elipsis_ratio")
    punctuation_ratio = FieldDescriptor("datatrove.punctuation_ratio")
    n_words = FieldDescriptor("datatrove.n_words")
    avg_word_length = FieldDescriptor("datatrove.avg_word_length")
    avg_words_per_line = FieldDescriptor("datatrove.avg_words_per_line")
    short_word_ratio_3 = FieldDescriptor("datatrove.short_word_ratio_3")
    long_word_ratio_7 = FieldDescriptor("datatrove.long_word_ratio_7")
    type_token_ratio = FieldDescriptor("datatrove.type_token_ratio")
    uppercase_word_ratio = FieldDescriptor("datatrove.uppercase_word_ratio")
    capitalized_word_ratio = FieldDescriptor("datatrove.capitalized_word_ratio")
    stop_word_ratio = FieldDescriptor("datatrove.stop_word_ratio")

    def __getitem__(self, metric: DataTroveMetric | str) -> FieldDescriptor:
        key = metric.value if isinstance(metric, DataTroveMetric) else metric
        return FieldDescriptor(f"datatrove.{key}")


class _ClassNamespace:
    def __init__(self, field_name: str, enum_cls: type[Topic] | type[ContentType]) -> None:
        self._field_name = field_name
        self._enum_cls = enum_cls
        self.label = FieldDescriptor(field_name, projection="TopClass")
        self.logits = FieldDescriptor(field_name, projection="Identity")
        for member in enum_cls:
            setattr(
                self,
                member.name.lower(),
                FieldDescriptor(field_name, projection={"ClassProbability": member.value}),
            )

    def __getitem__(self, label: Topic | ContentType | str) -> FieldDescriptor:
        value = label.value if isinstance(label, Enum) else label
        return FieldDescriptor(self._field_name, projection={"ClassProbability": value})

    def __getattr__(self, name: str) -> FieldDescriptor:
        if name.startswith("_"):
            raise AttributeError(name)
        member = self._enum_cls.__members__.get(name.upper())
        if member is None:
            raise AttributeError(name)
        return FieldDescriptor(self._field_name, projection={"ClassProbability": member.value})


class _LanguageNamespace:
    """Data-driven ISO language field registry (`p.language.en`, `p.language['fr']`, `p.language.label`)."""

    label = FieldDescriptor("language.label")

    def __getattr__(self, code: str) -> FieldDescriptor:
        if code.startswith("_"):
            raise AttributeError(code)
        normalized = code.rstrip("_")
        return FieldDescriptor(f"language.{normalized}")

    def __getitem__(self, code: str) -> FieldDescriptor:
        if not isinstance(code, str) or not code.strip():
            raise ValueError("language code must be a nonempty string")
        return FieldDescriptor(f"language.{code}")


class _EmbeddingNamespace:
    harrier = FieldDescriptor("embedding.harrier")

    def __getitem__(self, model: EmbeddingModel | str) -> FieldDescriptor:
        key = model.value if isinstance(model, EmbeddingModel) else model
        return FieldDescriptor(f"embedding.{key}")


text = _TextNamespace()
object = _ObjectNamespace()
document_id = _DocumentIdNamespace()
quality = _QualityNamespace()
datatrove = _DataTroveNamespace()
topic = _ClassNamespace("weborganizer.topic", Topic)
content_type = _ClassNamespace("weborganizer.content_type", ContentType)
language = _LanguageNamespace()
embedding = _EmbeddingNamespace()


# ---- Query Step Builders ----


def _scalar_to_rust(value: int | float | str | bool) -> dict[str, builtins.object]:
    if type(value) is bool:
        return {"Bool": value}
    if type(value) is int:
        return {"Int": value}
    if type(value) is float:
        return {"Float": value}
    if isinstance(value, str):
        return {"Text": value}
    raise TypeError(f"unsupported scalar value: {value!r}")


def where(predicate: FilterPredicate | DocumentIdPredicate) -> QueryOp:
    """Filter documents matching `predicate` (`p.where(p.text.characters >= 100)`)."""
    if isinstance(predicate, DocumentIdPredicate):
        return QueryOp(
            kind="document_ids",
            payload={"DocumentIds": {"ids": list(predicate.ids)}},
        )
    if isinstance(predicate, FilterPredicate):
        return QueryOp(
            kind="filter",
            payload={
                "Filter": {
                    "expr": {
                        "field": predicate.field,
                        "op": predicate.op,
                        "value": _scalar_to_rust(predicate.value),
                    },
                    "projection": predicate.projection,
                }
            },
            required_fields=(predicate.field,),
        )
    raise TypeError(
        f"where() expects a field comparison or document_id.is_in(...), got {predicate!r}"
    )


def _encode_orders(
    order_by: Iterable[OrderSpec],
) -> tuple[list[dict[str, builtins.object]], tuple[str, ...]]:
    orders: list[dict[str, builtins.object]] = []
    fields: list[str] = []
    for item in order_by:
        if not isinstance(item, OrderSpec):
            raise TypeError(f"order_by expects Field.asc()/desc(), got {item!r}")
        orders.append({"field": item.field, "descending": item.descending})
        fields.append(item.field)
    return orders, tuple(fields)


def dedupe(
    *,
    algorithm: DedupeAlgorithm | Literal["document", "line"] = "document",
    order_by: Iterable[OrderSpec] = (),
    span_mode: bool = False,
) -> QueryOp:
    """Remove exact duplicate documents or lines with deterministic tie-breaking."""
    algo = algorithm.value if isinstance(algorithm, DedupeAlgorithm) else algorithm
    if algo not in ("document", "line"):
        raise ValueError(f"unsupported dedupe algorithm: {algorithm!r}")
    orders, fields = _encode_orders(order_by)
    return QueryOp(
        kind="dedupe",
        payload={
            "ExactDedupe": {
                "order_by": orders,
                "line_level": algo == "line",
                "span_mode": span_mode,
            }
        },
        required_fields=fields,
    )


def indexed_dedupe(
    index: DedupeIndex | str,
    *,
    threshold: float | None = None,
    order_by: Iterable[OrderSpec] = (),
) -> QueryOp:
    """Deduplicate via native Rust exact-hash or MinHash/LSH index."""
    name = index.value if isinstance(index, DedupeIndex) else index
    if name not in (DedupeIndex.EXACT_DOCUMENT.value, DedupeIndex.MINHASH_LSH.value):
        raise ValueError(f"unknown dedupe index: {index!r}")
    if threshold is not None and (not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be finite in [0, 1]")
    orders, fields = _encode_orders(order_by)
    return QueryOp(
        kind="indexed_dedupe",
        payload={
            "IndexedDedupe": {
                "index_name": name,
                "threshold": threshold,
                "order_by": orders,
            }
        },
        required_fields=fields,
    )


def similarity_dedupe(
    *,
    threshold: float,
    n: int = 5,
    embedding: FieldDescriptor | None = None,
    order_by: Iterable[OrderSpec] = (),
) -> QueryOp:
    """Verified word n-gram Jaccard or embedding Cosine similarity deduplication."""
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite in [0, 1]")
    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer")
    orders, fields = _encode_orders(order_by)
    req_fields = list(fields)
    if embedding is not None:
        req_fields.append(embedding.name)
        algo = "cosine"
        emb_name: str | None = embedding.name
    else:
        algo = "jaccard"
        emb_name = None
    return QueryOp(
        kind="similarity_dedupe",
        payload={
            "SimilarityDedupe": {
                "algorithm": algo,
                "threshold": threshold,
                "n": n,
                "embedding_field": emb_name,
                "order_by": orders,
            }
        },
        required_fields=tuple(req_fields),
    )


@dataclass(frozen=True)
class Decontaminate:
    """Decontamination policy referencing a benchmark/held-out snapshot."""

    reference: builtins.object
    algorithm: Literal["ngram", "document", "line"] = "ngram"
    n: int = 13
    granularity: Literal["document", "span"] | RemovalUnit = "document"

    def __post_init__(self) -> None:
        if self.algorithm not in ("ngram", "document", "line"):
            raise ValueError(f"unsupported decontamination algorithm: {self.algorithm!r}")
        if self.algorithm == "ngram" and (type(self.n) is not int or self.n <= 0):
            raise ValueError("n must be a positive integer for n-gram decontamination")
        gran = (
            self.granularity.value
            if isinstance(self.granularity, RemovalUnit)
            else self.granularity
        )
        if gran not in ("document", "span"):
            raise ValueError(f"unsupported granularity: {self.granularity!r}")


# ---- Mixture, Splits, Tokenizer & Packing Policies ----


@dataclass(frozen=True)
class Splits:
    """Deterministic content-based train/validation/test split proportions."""

    train: float = 0.8
    validation: float = 0.1
    test: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("train", "validation", "test"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} split must be finite")
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} split must be in [0, 1]")
        if not math.isclose(
            math.fsum((self.train, self.validation, self.test)), 1.0, abs_tol=1e-12
        ):
            raise ValueError("split proportions must sum to one")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("split seed must be uint64")


@dataclass(frozen=True)
class RegMix:
    """Deterministic RegMix Dirichlet weight-proposal configuration."""

    seed: int = 0
    prior_power: float = 0.5
    concentration_range: tuple[float, float] = (0.1, 5.0)
    concentration_steps: int = 15
    minimum_weight: float = 2e-4
    oversample: int = 100

    def __post_init__(self) -> None:
        low, high = self.concentration_range
        if (
            any(
                isinstance(v, bool) or not math.isfinite(v) or v <= 0
                for v in (self.prior_power, low, high)
            )
            or low > high
        ):
            raise ValueError("prior_power and concentration_range must be positive and finite")
        if not math.isfinite(self.minimum_weight) or not 0.0 <= self.minimum_weight < 1.0:
            raise ValueError("minimum_weight must be finite in [0, 1)")
        if type(self.concentration_steps) is not int or self.concentration_steps <= 0:
            raise ValueError("concentration_steps must be positive")
        if type(self.oversample) is not int or self.oversample <= 0:
            raise ValueError("oversample must be positive")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be uint64")


@dataclass(frozen=True)
class Bounds:
    """Per-domain lower/upper weight bounds and optional max-epoch exposure limits."""

    lower: Mapping[str, float] | None = None
    upper: Mapping[str, float] | None = None
    max_epochs: int | None = None
    reference_tokens: int | None = None

    def __post_init__(self) -> None:
        for mapping in (self.lower or {}, self.upper or {}):
            for key, weight in mapping.items():
                if (
                    not isinstance(key, str)
                    or not key
                    or isinstance(weight, bool)
                    or not isinstance(weight, (int, float))
                    or not math.isfinite(weight)
                    or not 0.0 <= weight <= 1.0
                ):
                    raise ValueError("bounds require nonempty labels and finite weights in [0, 1]")
        if self.max_epochs is not None and (
            type(self.max_epochs) is not int or self.max_epochs <= 0
        ):
            raise ValueError("max_epochs must be positive")
        if self.reference_tokens is not None and (
            type(self.reference_tokens) is not int or self.reference_tokens <= 0
        ):
            raise ValueError("reference_tokens must be positive")


@dataclass(frozen=True)
class ByteTokenizer:
    """UTF-8 byte tokenizer mapping bytes 0..255 with no special tokens."""


@dataclass(frozen=True)
class GPT2Tokenizer:
    """Bundled GPT-2 BPE tokenizer executed directly in Rust."""


@dataclass(frozen=True)
class HuggingFaceTokenizerSpec:
    """Custom HuggingFace JSON tokenizer loaded directly in Rust."""

    json_bytes: bytes


TokenizerInput = ByteTokenizer | GPT2Tokenizer | HuggingFaceTokenizerSpec


def byte_tokenizer() -> ByteTokenizer:
    return ByteTokenizer()


def gpt2_tokenizer() -> GPT2Tokenizer:
    return GPT2Tokenizer()


def hugging_face_tokenizer(path: str | PathLike[str]) -> HuggingFaceTokenizerSpec:
    return HuggingFaceTokenizerSpec(Path(path).read_bytes())


@dataclass(frozen=True)
class Tokens:
    """Exact content-token budget paired with an optional tokenizer."""

    count: int
    tokenizer: TokenizerInput | None = None


@dataclass(frozen=True)
class Concat:
    """Concatenate tokenized documents with optional separator and tail drop/padding."""

    separator: int | None = None
    drop_remainder: bool = True
    pad_token: int | None = None

    def __post_init__(self) -> None:
        if type(self.drop_remainder) is not bool:
            raise TypeError("drop_remainder must be a bool")
        if self.drop_remainder == (self.pad_token is not None):
            raise ValueError("pad_token is required exactly when drop_remainder=False")
        for tok in (self.separator, self.pad_token):
            if tok is not None and (type(tok) is not int or not 0 <= tok < 2**32):
                raise ValueError("separator and pad_token must be uint32")


def concat(
    *,
    separator: int | None = None,
    drop_remainder: bool = True,
    pad_token: int | None = None,
) -> Concat:
    return Concat(separator=separator, drop_remainder=drop_remainder, pad_token=pad_token)


# ---- Source & Reader Topology ----


@dataclass(frozen=True)
class Source:
    key: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not isinstance(self.text, str):
            raise TypeError("source key and text must be strings")
        if not self.key:
            raise ValueError("source key must not be empty")
        self.key.encode("utf-8")
        self.text.encode("utf-8")

    @classmethod
    def read(cls, key: str, path: str | PathLike[str]) -> Self:
        try:
            return cls(key, Path(path).read_bytes().decode("utf-8"))
        except (OSError, UnicodeError) as exc:
            raise ValueError(str(exc)) from exc

    @classmethod
    def read_jsonl(
        cls,
        path: str | PathLike[str],
        *,
        text_column: str = "text",
        key_column: str | None = None,
        key_prefix: str | None = None,
        limit: int | None = None,
    ) -> Iterator[Self]:
        """Yield one `Source` per UTF-8 JSONL row (plain or `.gz`)."""
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("JSONL limit must be a nonnegative integer or None")
        file_path = Path(path)
        prefix = file_path.name.removesuffix(".gz") if key_prefix is None else key_prefix
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("JSONL key prefix must be a nonempty string")
        opener = gzip.open if file_path.suffix == ".gz" else open
        seen: set[str] = set()
        with opener(file_path, "rt", encoding="utf-8") as stream:
            for ordinal, line in enumerate(islice(stream, limit)):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("record must be an object")
                    doc_text = row[text_column]
                    key = row[key_column] if key_column is not None else f"{prefix}/{ordinal:08d}"
                    item = cls(key, doc_text)
                    if key in seen:
                        raise ValueError("duplicate document key")
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{file_path}: row {ordinal + 1}: {exc}") from exc
                seen.add(key)
                yield item


@dataclass(frozen=True)
class HuggingFaceSource:
    """Stream a HuggingFace Hub dataset, pinning branch/tag revisions at capture."""

    repository: str
    dataset: str | None = None
    configuration: str | None = None
    split: str = "train"
    revision: str = "main"
    text_column: str = "text"
    key_column: str | None = None

    def __post_init__(self) -> None:
        for name in ("repository", "split", "revision", "text_column"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("dataset", "configuration", "key_column"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string or None")

    def resolve(self) -> tuple[str, str | None, str, str]:
        repo = self.repository if self.dataset is None else f"{self.repository}/{self.dataset}"
        rev = self.revision
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            from huggingface_hub import HfApi

            rev = str(HfApi().dataset_info(repo, revision=rev).sha)
        config = self.configuration
        if config is None and repo == "allenai/c4":
            config = "en"
        return repo, config, self.split, rev


@dataclass(frozen=True)
class Topology:
    """Distributed rank and worker stride topology for deterministic dataset reading."""

    rank: int = 0
    world_size: int = 1
    worker: int = 0
    workers_per_rank: int = 1

    def partition(self) -> tuple[int, int]:
        values = (self.rank, self.world_size, self.worker, self.workers_per_rank)
        if (
            any(type(v) is not int or not 0 <= v < 2**32 for v in values)
            or not 0 <= self.rank < self.world_size
            or not 0 <= self.worker < self.workers_per_rank
        ):
            raise ValueError("invalid reader rank/worker topology")
        return (
            self.rank * self.workers_per_rank + self.worker,
            self.world_size * self.workers_per_rank,
        )


DomainInput = type[Topic] | type[ContentType] | type[Language] | FieldDescriptor | Mapping[str, str]
SourceInput = Iterable[Source] | HuggingFaceSource | Sequence[Source]
