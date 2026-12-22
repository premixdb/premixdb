"""Automated end-to-end verification for the README example and every script in examples/."""

from __future__ import annotations

import ast
import json
import re
import runpy
import subprocess
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import is_dataclass, replace
from io import StringIO
from pathlib import Path
from types import FunctionType
from typing import cast
from unittest.mock import patch

import pytest
import torch

import premixdb as p
from premixdb.cli.main import _shell_banner
from premixdb.enrichment import language as language_service
from premixdb.enrichment.types import ComputedRow, field
from premixdb.enrichment.types import Document as FeatureDocument
from premixdb.internal import derivation_pb2 as d
from premixdb.runtime import enrichment
from premixdb.v1 import field_pb2 as f

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class _OfflineModels:
    """Deterministic local substitute for remote HuggingFace / fastText model downloads."""

    definition = {"provider": "example-verify-offline", "version": 1}
    cache_scope = "document"

    def __init__(self, policy: d.EnrichmentProducer) -> None:
        if policy.HasField("language"):
            self.fields = (
                field("language.en"),
                field("language.fr"),
                field("language.label", element_type=f.VALUE_STRING),
            )
        elif policy.model.kind == d.ModelProducer.TOPIC:
            self.fields = (field("weborganizer.topic", width=24, classes=tuple(p.Topic)),)
        elif policy.model.kind == d.ModelProducer.CONTENT_TYPE:
            self.fields = (
                field("weborganizer.content_type", width=24, classes=tuple(p.ContentType)),
            )
        else:
            self.fields = (
                field("quality.writing_style"),
                field("quality.required_expertise"),
                field("quality.facts_and_trivia"),
                field("quality.educational_value"),
            )

    def compute(self, documents: Sequence[FeatureDocument]) -> list[ComputedRow]:
        rows: list[ComputedRow] = []
        for idx, doc in enumerate(documents):
            even = idx % 2 == 0
            values: dict[str, object] = {
                "language.en": 0.995 if doc.text else None,
                "language.fr": 0.005 if doc.text else None,
                "language.label": "en" if doc.text else None,
                "quality.writing_style": 1.5,
                "quality.required_expertise": 1.0,
                "quality.facts_and_trivia": 1.0,
                "quality.educational_value": 2.0 if even else 0.5,
                "weborganizer.topic": [
                    10.0 if label is (p.Topic.SCIENCE_AND_TECH if even else p.Topic.TRAVEL) else 0.0
                    for label in p.Topic
                ],
                "weborganizer.content_type": [
                    10.0
                    if label is (p.ContentType.TUTORIAL if even else p.ContentType.NEWS_ARTICLE)
                    else 0.0
                    for label in p.ContentType
                ],
            }
            rows.append(
                cast(
                    ComputedRow,
                    {"id": doc.id, **{spec.name: values[spec.name] for spec in self.fields}},
                )
            )
        return rows


def _offline_enrichment_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    real_producer = enrichment.producer
    monkeypatch.setattr(
        enrichment,
        "producer",
        lambda policy: (
            real_producer(policy)
            if policy.HasField("datatrove") or policy.HasField("dupekit")
            else _OfflineModels(policy)
        ),
    )

    class _LangOnly:
        definition = {"provider": "example-verify-lang", "version": 1}
        cache_scope = "document"
        fields = (field("language.en"), field("language.label", element_type=f.VALUE_STRING))

        def compute(self, documents: Sequence[FeatureDocument]) -> list[ComputedRow]:
            return [
                {"id": doc.id, "language.en": 0.999, "language.label": "en"} for doc in documents
            ]

    monkeypatch.setattr(language_service, "LanguageScores", lambda *a, **kw: _LangOnly())

    try:
        from datatrove.pipeline.filters.c4_filters import C4BadWordsFilter

        monkeypatch.setattr(
            C4BadWordsFilter, "_get_badwords", lambda self, lang: re.compile(r"\bblocked\b")
        )
    except ImportError:
        pass


def test_readme_example_runs_offline_with_packaged_demo_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute the exact README.md Python blocks with NO mocked enrichment."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)\n```", readme, re.DOTALL)
    assert len(blocks) >= 2

    storage = tmp_path / ".premixdb"
    monkeypatch.setenv("PREMIXDB_STORAGE", str(storage))
    with p.PremixDB() as bootstrap:
        banner = _shell_banner(bootstrap)
        assert "demo" in banner
        assert bootstrap.Corpus("demo").profile().documents == 8
        assert bootstrap.Corpus("benchmark").profile().documents == 1

    # Ensure zero remote model downloads are attempted; packaged demo-enrichment.json handles demo.
    with (
        patch("datasets.load_dataset", side_effect=AssertionError("README fetched remote data")),
        patch(
            "premixdb.enrichment.models._sequence_model",
            side_effect=AssertionError("README downloaded a neural model"),
        ),
    ):
        namespace: dict[str, object] = {}
        opened_db: p.PremixDB | None = None
        try:
            for index, code in enumerate(blocks):
                tree = ast.parse(code)
                if index == len(blocks) - 1 and isinstance(tree.body[-1], ast.Expr):
                    tree.body[-1] = ast.copy_location(
                        ast.Assign(
                            targets=[ast.Name(id="batch", ctx=ast.Store())],
                            value=tree.body[-1].value,
                        ),
                        tree.body[-1],
                    )
                    ast.fix_missing_locations(tree)
                exec(compile(tree, f"README.md:block-{index + 1}", "exec"), namespace)
                if opened_db is None and isinstance(namespace.get("db"), p.PremixDB):
                    opened_db = cast(p.PremixDB, namespace["db"])
        finally:
            if opened_db is not None:
                opened_db.close()

    mixtures = namespace["mixtures"]
    assert isinstance(mixtures, p.DataMixture)
    assert len(mixtures) == 1
    batch = cast(dict[str, torch.Tensor], namespace["batch"])
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert tuple(batch["input_ids"].shape) == (1, 2048)
    assert tuple(batch["attention_mask"].shape) == (1, 2048)
    assert tuple(batch["labels"].shape) == (1, 2048)
    # 3 content tokens + 1 EOS separator = 4 attended tokens; rest masked as -100.
    assert int(batch["attention_mask"].sum().item()) == 4
    assert bool((batch["labels"][batch["attention_mask"] == 0] == -100).all().item())


def test_readme_example_runs_inside_premixdb_shell_subprocess(tmp_path: Path) -> None:
    """Pipe the exact README example block into `python -m premixdb shell`."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)\n```", readme, re.DOTALL)
    example_block = blocks[-1]
    lines = example_block.strip().splitlines()
    lines[-1] = f"batch = {lines[-1]}"
    script = (
        "\n".join(lines)
        + "\nprint('SHELL_README_OK', tuple(batch['input_ids'].shape), int(batch['attention_mask'].sum().item()))\nexit()\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "premixdb", "--storage", str(tmp_path / "shell-store"), "shell"],
        input=script,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SHELL_README_OK (1, 2048) 4" in result.stdout


def _all_numbered_examples() -> list[Path]:
    return sorted(EXAMPLES.glob("[0-9][0-9]_*.py"))


@pytest.mark.parametrize(
    "script",
    _all_numbered_examples(),
    ids=lambda path: path.name,
)
def test_every_numbered_example_runs(
    script: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify every numbered script in examples/ runs end-to-end without error."""
    _offline_enrichment_patch(monkeypatch)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    namespace = runpy.run_path(str(script), run_name="example_verify")
    main = namespace["main"]
    assert isinstance(main, FunctionType)

    storage = tmp_path / script.stem
    if script.name.startswith("11_"):
        # Bound training steps/width so the full RegMix ablation runs in ~1s.
        for category, overrides in (
            ("DATA", {"storage": storage, "limit": 24}),
            ("TRAINING", {"steps": 2, "batch_size": 2}),
            ("MODEL", {"sequence_length": 16, "width": 16}),
            ("EVALUATION", {"batches": 1}),
            ("MIX", {"candidates": 2}),
        ):
            cfg = main.__globals__[category]
            assert is_dataclass(cfg) and not isinstance(cfg, type)
            main.__globals__[category] = replace(cfg, **overrides)
    else:
        main.__globals__["STORAGE"] = storage

    output = StringIO()
    old_threads = torch.get_num_threads()
    try:
        with redirect_stdout(output):
            main()
    finally:
        torch.set_num_threads(old_threads)
    text = output.getvalue()
    assert text.strip(), f"{script.name} produced no output"
    if script.name.startswith("11_"):
        report = json.loads((storage / "results/report.json").read_text(encoding="utf-8"))
        assert len(report["runs"]) == 2
        assert report["selected"] in {"regmix-0", "regmix-1"}


@pytest.mark.parametrize("model", ["falcon", "gopher", "t5"])
def test_recipe_apply_example_runs(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipes import apply

    _offline_enrichment_patch(monkeypatch)
    monkeypatch.setattr(apply, "MODEL", model)
    monkeypatch.setattr(apply, "STORAGE", tmp_path / f"apply-{model}")
    monkeypatch.setattr(apply, "LIMIT", 16)
    output = StringIO()
    with redirect_stdout(output):
        apply.main()
    assert f"Recipe adaptation: {model}" in output.getvalue()


@pytest.mark.parametrize("model", ["llama", "falcon", "gopher", "t5", "gpt3"])
def test_recipe_mix_example_runs(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipes import falcon, gopher, gpt3, llama, mix, t5

    recipes = {"falcon": falcon, "gopher": gopher, "gpt3": gpt3, "llama": llama, "t5": t5}
    inputs = {}
    for category in recipes[model].WEIGHTS:
        path = tmp_path / f"{category}.jsonl"
        text = f"{category} sample document with enough text to pack cleanly across splits. " * 6
        path.write_text(
            "".join(json.dumps({"text": f"doc-{i} {text}"}) + "\n" for i in range(6)),
            encoding="utf-8",
        )
        inputs[category] = path
    monkeypatch.setattr(mix, "MODEL", model)
    monkeypatch.setattr(mix, "INPUTS", inputs)
    monkeypatch.setattr(mix, "STORAGE", tmp_path / f"mix-{model}")
    monkeypatch.setattr(mix, "TOKENS", 64)
    monkeypatch.setattr(mix, "SEQUENCE_LENGTH", 16)
    monkeypatch.setattr(mix, "TOKENIZER", p.ByteTokenizer())
    output = StringIO()
    with redirect_stdout(output):
        mix.main()
    assert f"Model recipe: {model}" in output.getvalue()


def test_recipes_readme_python_snippet_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute the Python snippet documented in examples/recipes/README.md."""
    _offline_enrichment_patch(monkeypatch)
    readme = (EXAMPLES / "recipes/README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)\n```", readme, re.DOTALL)
    assert blocks
    code = blocks[0].replace('".cache/my-crawl"', repr(str(tmp_path / "my-crawl")))
    monkeypatch.syspath_prepend(str(ROOT))
    output = StringIO()
    namespace: dict[str, object] = {}
    with redirect_stdout(output):
        exec(compile(code, "examples/recipes/README.md:snippet-1", "exec"), namespace)
    assert "dataset" in namespace
    assert output.getvalue().strip()
