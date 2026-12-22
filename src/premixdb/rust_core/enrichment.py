"""Packaged demo enrichment fixture and Python enrichment provider callbacks for the Rust core."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from importlib.resources import files
from typing import Protocol

import _premixdb_core as _core


class ColumnPayload(Protocol):
    """Callback computing enrichment columns for a batch of `(doc_id, source_key, text)` tuples.

    Returns a mapping from `field_name` -> Rust `ColumnData` JSON dict, e.g.:
    `{"Float64": [0.9, 0.2]}` or `{"Vector": {"width": 24, "classes": [...], "values": [...]}}`.
    """

    def __call__(
        self, field_names: Sequence[str], documents: Sequence[tuple[str, str, str]]
    ) -> dict[str, dict[str, object]]: ...


EnrichmentCallback = Callable[
    [Sequence[str], Sequence[tuple[str, str, str]]],
    dict[str, dict[str, object]],
]


def packaged_demo_fixture_bytes() -> bytes:
    """Return the frozen `demo-enrichment.json` bytes bundled with the package."""
    return files("premixdb").joinpath("data/demo-enrichment.json").read_bytes()


def packaged_gpt2_tokenizer_bytes() -> bytes:
    """Return the bundled GPT-2 `tokenizer.json` bytes."""
    return files("premixdb").joinpath("data/gpt2-tokenizer.json").read_bytes()


def ensure_columns(
    engine: _core.Engine,
    snapshot_id: str,
    field_names: Sequence[str],
    *,
    provider: EnrichmentCallback | None = None,
) -> None:
    """Ensure every requested non-intrinsic enrichment column exists on `snapshot_id`.

    First tries the packaged `demo-enrichment.json` fixture (zero ML downloads on demo speeches).
    For any remaining missing columns, invokes `provider` if supplied.
    """
    intrinsic = {"text.bytes", "text.characters", "object.uri", "source.corpus_id"}
    missing = [
        name
        for name in dict.fromkeys(field_names)
        if name not in intrinsic
        and not name.startswith("datatrove.")
        and not engine.has_column(snapshot_id, name)
    ]
    if not missing:
        return

    # Try packaged demo enrichment fixture before invoking any Python ML callback.
    populated = set(
        engine.apply_demo_enrichment_fixture(snapshot_id, packaged_demo_fixture_bytes())
    )
    still_missing = [name for name in missing if name not in populated]
    if not still_missing:
        return

    if provider is None:
        raise ValueError(
            f"enrichment columns {still_missing!r} are not cached and no enrichment provider was supplied"
        )

    documents = engine.snapshot_documents(snapshot_id)
    computed = provider(still_missing, documents)
    for name in still_missing:
        if name not in computed:
            raise ValueError(f"enrichment provider did not produce required column {name!r}")
        engine.save_column_json(snapshot_id, name, json.dumps(computed[name]))
