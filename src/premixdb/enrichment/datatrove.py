"""Native Rust single-pass text and word statistics (replacing DataTrove + spaCy)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Iterator, Protocol, Sequence, cast

import _premixdb_core as _core
from premixdb.contracts import Metadata, Scalar
from premixdb.enrichment.types import ComputedRow, Document, check_documents, field
from premixdb.v1 import field_pb2 as f

DOC_METRICS = (
    "length",
    "white_space_ratio",
    "non_alpha_digit_ratio",
    "digit_ratio",
    "uppercase_ratio",
    "elipsis_ratio",
    "punctuation_ratio",
)
WORD_METRICS = (
    "n_words",
    "avg_word_length",
    "avg_words_per_line",
    "short_word_ratio_3",
    "long_word_ratio_7",
    "type_token_ratio",
    "uppercase_word_ratio",
    "capitalized_word_ratio",
    "stop_word_ratio",
)


class TroveDocument(Protocol):
    @property
    def id(self) -> str | int: ...
    @property
    def text(self) -> str: ...
    @property
    def metadata(self) -> Mapping[str, object]: ...


def from_datatrove(documents: Iterable[TroveDocument], *, namespace: str) -> Iterator[Document]:
    """Bridge any DataTrove-like reader/extractor; namespace disambiguates sources."""
    if not namespace:
        raise ValueError("a source namespace is required")
    for doc in documents:
        url = doc.metadata.get("url")
        if url is not None and not isinstance(url, str):
            raise ValueError("document URL must be a string")
        yield Document(f"{len(namespace)}:{namespace}:{doc.id}", doc.text, url)


class DataTroveFields:
    """Single-pass native Rust text & word statistics provider.

    Empty-text ratios are null (undefined), with length/n_words equal to zero.
    """

    def __init__(self, *, language: str = "en") -> None:
        self.language = language

    @property
    def definition(self) -> dict[str, Metadata]:
        """Describe the pinned engine version and settings that determine output identity."""
        return {
            "provider": "premixdb-rust-stats",
            "version": 1,
            "engine_version": _core.ENGINE_VERSION,
            "language": self.language,
            "empty_ratios": "null",
            "word_tokenizer": "unicode-segmentation-uax29",
        }

    @property
    def fields(self) -> tuple[f.Field, ...]:
        """Return the field definitions produced for each input document."""
        return tuple(
            field(
                f"datatrove.{key}",
                element_type=f.VALUE_INT64 if key in ("length", "n_words") else f.VALUE_FLOAT64,
            )
            for key in (*DOC_METRICS, *WORD_METRICS)
        )

    cache_scope = "document"

    def compute(self, documents: Sequence[Document]) -> list[ComputedRow]:
        """Compute all 16 metrics in parallel in Rust, preserving input order."""
        check_documents(documents)
        if not documents:
            return []
        stats_list = cast(
            list[dict[str, Scalar]],
            json.loads(_core.compute_text_stats_json([doc.text for doc in documents])),
        )
        rows: list[ComputedRow] = []
        for doc, stats in zip(documents, stats_list, strict=True):
            row: dict[str, object] = {"id": doc.id}
            for key in (*DOC_METRICS, *WORD_METRICS):
                row[f"datatrove.{key}"] = stats[key]
            rows.append(cast(ComputedRow, row))
        return rows
