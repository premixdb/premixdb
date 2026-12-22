"""Packaged demo fixture and optional Python ML enrichment callbacks for `_premixdb_core`."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from importlib.resources import files

from premixdb import _premixdb_core as _core
from premixdb.expr import ContentType, Quality, Topic

# Batch callback signature: (missing_field_names, [(doc_id, source_key, text)]) -> {field_name: ColumnData JSON dict}
EnrichmentProvider = Callable[
    [Sequence[str], Sequence[tuple[str, str, str]]],
    dict[str, dict[str, object]],
]

# Optional module-level provider override (used by tests or custom local ML setups).
default_provider: EnrichmentProvider | None = None

_INTRINSIC_FIELDS = frozenset({"text.bytes", "text.characters", "object.uri", "source.corpus_id"})


def packaged_demo_fixture_bytes() -> bytes:
    """Return the frozen `demo-enrichment.json` bytes bundled with the package."""
    return files("premixdb").joinpath("data/demo-enrichment.json").read_bytes()


def packaged_gpt2_tokenizer_bytes() -> bytes:
    """Return the bundled GPT-2 `tokenizer.json` bytes."""
    return files("premixdb").joinpath("data/gpt2-tokenizer.json").read_bytes()


def inference_device() -> str:
    """Return the preferred PyTorch device ('cuda', 'mps', or 'cpu')."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _compute_optional_ml_columns(
    field_names: Sequence[str],
    documents: Sequence[tuple[str, str, str]],
) -> dict[str, dict[str, object]]:
    """Optional lazy Python ML provider (requires `premixdb[models]` + `premixdb[torch]`)."""
    result: dict[str, dict[str, object]] = {}
    texts = [text for _, _, text in documents]

    need_quality = [f for f in field_names if f.startswith("quality.")]
    if need_quality:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Quality scoring requires optional extras: install with `pip install premixdb[torch,models]`"
            ) from exc

        repo = "princeton-nlp/QuRater-1.3B"
        tok = AutoTokenizer.from_pretrained(repo)
        assert tok is not None
        model = AutoModelForSequenceClassification.from_pretrained(repo).eval()
        dims = [q.value for q in Quality]
        scores_by_dim: dict[str, list[float | None]] = {f"quality.{d}": [] for d in dims}
        with torch.no_grad():
            for text in texts:
                if not text.strip():
                    for d in dims:
                        scores_by_dim[f"quality.{d}"].append(None)
                    continue
                encoded = tok(text, truncation=True, max_length=512, return_tensors="pt")
                logits = model(**encoded).logits[0].tolist()
                for d, val in zip(dims, logits, strict=False):
                    scores_by_dim[f"quality.{d}"].append(float(val))
        for name in need_quality:
            result[name] = {"Float64": scores_by_dim[name]}

    for field_name, repo, classes in (
        (
            "weborganizer.topic",
            "WebOrganizer/TopicClassifier",
            [t.value for t in Topic],
        ),
        (
            "weborganizer.content_type",
            "WebOrganizer/FormatClassifier",
            [c.value for c in ContentType],
        ),
    ):
        if field_name in field_names:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    f"{field_name} requires optional extras: install with `pip install premixdb[torch,models]`"
                ) from exc

            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
            assert tok is not None
            model = AutoModelForSequenceClassification.from_pretrained(
                repo, trust_remote_code=True
            ).eval()
            vectors: list[list[float] | None] = []
            with torch.no_grad():
                for text in texts:
                    if not text.strip():
                        vectors.append(None)
                        continue
                    encoded = tok(text, truncation=True, max_length=512, return_tensors="pt")
                    logits = model(**encoded).logits[0].tolist()
                    vectors.append([float(v) for v in logits])
            result[field_name] = {
                "Vector": {"width": len(classes), "classes": classes, "values": vectors}
            }

    need_lang = [f for f in field_names if f.startswith("language.")]
    if need_lang:
        try:
            import fasttext  # type: ignore[import-not-found]
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "Language identification requires optional extras: install with `pip install premixdb[models]`"
            ) from exc

        model_path = hf_hub_download("facebook/fasttext-language-identification", "model.bin")
        lid = fasttext.load_model(model_path)
        labels: list[str | None] = []
        prob_cols: dict[str, list[float | None]] = {
            f: [] for f in need_lang if f != "language.label"
        }
        for text in texts:
            clean = text.replace("\n", " ").strip()
            if not clean:
                labels.append(None)
                for col in prob_cols.values():
                    col.append(None)
                continue
            preds, probs = lid.predict(clean, k=5)
            mapping = {
                str(lbl).removeprefix("__label__").split("_")[0]: float(prob)
                for lbl, prob in zip(preds, probs, strict=True)
            }
            labels.append(next(iter(mapping), None))
            for fname, col in prob_cols.items():
                code = fname.removeprefix("language.")
                col.append(mapping.get(code, 0.0))
        if "language.label" in need_lang:
            result["language.label"] = {"Text": labels}
        for fname, col in prob_cols.items():
            result[fname] = {"Float64": col}

    if "embedding.harrier" in field_names:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Harrier embeddings require optional extras: install with `pip install premixdb[torch,models]`"
            ) from exc

        encoder = SentenceTransformer("microsoft/harrier-oss-v1-0.6b")
        raw = encoder.encode(texts, normalize_embeddings=True).tolist()
        width = len(raw[0]) if raw else 0
        result["embedding.harrier"] = {
            "Vector": {
                "width": width,
                "classes": [],
                "values": [[float(x) for x in v] for v in raw],
            }
        }

    return result


def ensure_columns(
    engine: _core.Engine,
    snapshot_id: str,
    field_names: Sequence[str],
    *,
    provider: EnrichmentProvider | None = None,
) -> None:
    """Ensure every required enrichment column is populated on `snapshot_id`.

    Intrinsic fields (`text.*`, `object.uri`, `source.corpus_id`) and native Rust text
    statistics (`datatrove.*`) are handled directly by `_premixdb_core`.
    """
    missing = [
        name
        for name in dict.fromkeys(field_names)
        if name not in _INTRINSIC_FIELDS
        and not name.startswith("datatrove.")
        and not engine.has_column(snapshot_id, name)
    ]
    if not missing:
        return

    # Packaged demo fixture takes priority (zero downloads for demo speeches).
    populated = set(
        engine.apply_demo_enrichment_fixture(snapshot_id, packaged_demo_fixture_bytes())
    )
    still_missing = [name for name in missing if name not in populated]
    if not still_missing:
        return

    callback = provider if provider is not None else default_provider
    documents = engine.snapshot_documents(snapshot_id)
    computed = (
        callback(still_missing, documents)
        if callback is not None
        else _compute_optional_ml_columns(still_missing, documents)
    )
    for name in still_missing:
        if name not in computed:
            raise ValueError(f"enrichment provider did not produce required column {name!r}")
        engine.save_column_json(snapshot_id, name, json.dumps(computed[name]))
