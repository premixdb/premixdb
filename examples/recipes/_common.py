"""Shared adapters for preprocessing text before an immutable capture."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

import premixdb as p
from premixdb import _premixdb_core as _core


def gopher_sources(sources: Iterable[p.Source]) -> Iterator[p.Source]:
    """Apply MassiveWeb quality rules and Table A1 repetition thresholds natively in Rust."""
    items = [src for src in sources if src.text.strip()]
    if not items:
        return
    flags = _core.gopher_filter_texts([src.text for src in items])
    for src, keep in zip(items, flags, strict=True):
        if keep:
            yield src


def source_weights(
    fractions: Mapping[str, float], snapshots: Mapping[str, p.Snapshot]
) -> dict[str, float]:
    """Bind every published source category to a distinct captured corpus."""
    if set(fractions) != set(snapshots):
        missing = sorted(set(fractions) - set(snapshots))
        extra = sorted(set(snapshots) - set(fractions))
        raise ValueError(
            f"source categories must match the recipe: missing={missing}, extra={extra}"
        )
    result = {snapshots[name].corpus_id: fraction for name, fraction in fractions.items()}
    if len(result) != len(snapshots):
        raise ValueError("each source category requires a distinct corpus")
    return result
