"""C4 adaptation: https://arxiv.org/abs/1910.10683, §2.2 and §3.4.1."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import premixdb as p
from premixdb import _premixdb_core as _core

# Unlabeled corpus only; the final T5 recipe also mixed supervised tasks.
WEIGHTS = {"c4": 1.0}

# Optional regex pattern for blocked words (matches offline without downloading external lists).
BAD_WORDS_PATTERN: str | None = None


def sources(
    crawl: Iterable[p.Source], *, bad_words_pattern: str | None = None
) -> Iterator[p.Source]:
    """Clean lines and apply the C4 sentence/word quality rules natively in Rust.

    Uses the paper's 3 sentences / 5 words thresholds (§2.2).
    """
    items = [src for src in crawl if src.text.strip()]
    if not items:
        return
    pattern = BAD_WORDS_PATTERN if bad_words_pattern is None else bad_words_pattern
    cleaned = _core.c4_filter_texts(
        [src.text for src in items],
        min_num_sentences=3,
        min_words_per_line=5,
        badwords_pattern=pattern,
    )
    for src, text in zip(items, cleaned, strict=True):
        if text is not None and text.strip():
            yield p.Source(src.key, text)


def query(snapshot: p.Snapshot) -> p.Query:
    """Select cleaned English pages; adapt language ID and dedupe to premixdb.

    Run sources() before capture. fastText >=0.99 replaces the paper's langdetect;
    exact-document dedupe does not implement the original three-sentence spans.
    """
    return snapshot.query(
        steps=[p.where(p.language.en >= 0.99), p.dedupe(order_by=[p.object.uri.asc()])]
    )
