"""The README's public workflows backed by the Rust core engine."""

from __future__ import annotations

import ast
import re
import tempfile
import unittest
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import premixdb as p
from premixdb import enrichment
from premixdb.cli import _shell_banner


def _tutorial_provider(
    field_names: Sequence[str], documents: Sequence[tuple[str, str, str]]
) -> dict[str, dict[str, object]]:
    topics = [t.value for t in p.Topic]
    formats = [c.value for c in p.ContentType]
    out: dict[str, dict[str, object]] = {}
    for name in field_names:
        if name == "language.en":
            out[name] = {"Float64": [0.95 if text else None for _, _, text in documents]}
        elif name == "language.fr":
            out[name] = {"Float64": [0.05 if text else None for _, _, text in documents]}
        elif name == "language.label":
            out[name] = {"Text": ["en" if text else None for _, _, text in documents]}
        elif name == "quality.educational_value":
            out[name] = {
                "Float64": [
                    2.0 if (text.startswith("Science") or "research" in text.lower()) else 0.5
                    for _, _, text in documents
                ]
            }
        elif name == "quality.writing_style":
            out[name] = {"Float64": [0.9 for _ in documents]}
        elif name == "weborganizer.topic":
            vecs = []
            for _, _, text in documents:
                sci = text.startswith("Science") or "research" in text.lower()
                target = p.Topic.SCIENCE_AND_TECH if sci else p.Topic.EDUCATION_AND_JOBS
                vecs.append([10.0 if label is target else 0.0 for label in p.Topic])
            out[name] = {"Vector": {"width": len(topics), "classes": topics, "values": vecs}}
        elif name == "weborganizer.content_type":
            vecs = []
            for _, _, text in documents:
                sci = text.startswith("Science") or "research" in text.lower()
                target = p.ContentType.TUTORIAL if sci else p.ContentType.NEWS_ARTICLE
                vecs.append([10.0 if label is target else 0.0 for label in p.ContentType])
            out[name] = {"Vector": {"width": len(formats), "classes": formats, "values": vecs}}
    return out


class ReadmeWorkflows(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.db = p.PremixDB(storage=self.root, enrichment=_tutorial_provider)
        self.addCleanup(self.db.close)

    def test_package_reads_its_current_version(self) -> None:
        from importlib.metadata import PackageNotFoundError, version

        from premixdb.version import current_version

        self.assertEqual(p.__version__, version("premixdb"))
        self.assertEqual(self.db.version, p.__version__)
        with patch("premixdb.version.version", side_effect=PackageNotFoundError):
            import tomllib

            project = Path(__file__).resolve().parents[1] / "pyproject.toml"
            expected = tomllib.loads(project.read_text())["project"]["version"]
            self.assertEqual(current_version(), expected)

    def test_hub_defaults_pin_revision_and_capture_only_the_requested_rows(self) -> None:
        consumed: list[int] = []

        def rows() -> Iterator[dict[str, str]]:
            for i in range(3):
                consumed.append(i)
                yield {"text": f"document {i}"}

        api = Mock()
        api.dataset_info.return_value = SimpleNamespace(sha="a" * 40)
        with (
            patch("huggingface_hub.HfApi", return_value=api),
            patch("datasets.load_dataset", side_effect=lambda *args, **kwargs: rows()) as load,
        ):
            snapshot = self.db.Corpus("c4", source=p.HuggingFaceSource("allenai", "c4"), limit=2)
        self.assertEqual(consumed, [0, 1])
        self.assertEqual(snapshot.profile().documents, 2)
        self.assertEqual(load.call_args.args, ("allenai/c4", "en"))
        self.assertEqual(
            load.call_args.kwargs, dict(split="train", revision="a" * 40, streaming=True)
        )
        api.dataset_info.assert_called_once_with("allenai/c4", revision="main")
        self.assertEqual(self.db.Corpus("c4").id, snapshot.id)
        repo, config, split, rev = p.HuggingFaceSource(
            "org/data",
            configuration="small",
            split="validation",
            revision="b" * 40,
            text_column="body",
            key_column="key",
        ).resolve()
        self.assertEqual((repo, config, split, rev), ("org/data", "small", "validation", "b" * 40))

    def test_named_snapshots_survive_restart_and_do_not_follow_later_captures(self) -> None:
        with self.assertRaisesRegex(ValueError, "capture with"):
            self.db.Corpus("absent")
        first = self.db.Corpus("history", [p.Source("a", "first")])
        opened = self.db.Corpus("history")
        second = self.db.Corpus("history", [p.Source("a", "second")], base=first)
        self.assertIsInstance(opened, p.Snapshot)
        self.assertEqual(opened.preview()[0]["text"], "first")
        self.assertNotEqual(first.id, second.id)
        with self.assertRaises(ValueError):
            self.db.Corpus("history", [p.Source("a", "bad"), p.Source("a", "duplicate")])
        self.db.close()
        with p.PremixDB(storage=self.root, cache_bytes=0) as reopened:
            self.assertEqual(reopened.Corpus("history").id, second.id)
            self.assertEqual(reopened._snapshot(first.id).preview()[0]["text"], "first")

    def test_wrong_base_is_rejected_before_consuming_or_resolving_sources(self) -> None:
        base = self.db.Corpus("base", [])
        consumed: list[str] = []

        def sources() -> Iterator[p.Source]:
            consumed.append("read")
            yield p.Source("a", "unused")

        with self.assertRaisesRegex(ValueError, "base snapshot must belong to the same corpus"):
            self.db.Corpus("target", sources(), base=base)
        self.assertEqual(consumed, [])

    def test_query_mix_inspect_torch_and_lineage_work_together(self) -> None:
        from torch.utils.data import DataLoader

        sources = [
            p.Source(
                "science", "Science explains how stars form and how planets move around them."
            ),
            p.Source(
                "education",
                "Learning works best when students discuss ideas and practise new skills daily.",
            ),
            p.Source("short", "too short"),
        ]
        snapshot = self.db.Corpus("c4", sources)
        steps = [p.where(p.language.en > 0.8), p.where(p.datatrove.n_words >= 10)]
        query = self.db.Corpus("c4").query(steps=steps)
        self.assertEqual(query.id, snapshot.query(steps=steps).id)
        self.assertEqual(query.profile().output_documents, 2)
        mixtures = query.mix(
            domains=p.Topic,
            weights=p.RegMix(),
            n_candidates=3,
            tokenizer=p.ByteTokenizer(),
            tokens=32,
            sequence_length=64,
        )
        self.assertEqual(len(mixtures), 3)
        self.assertEqual(
            set(mixtures.weights[0]),
            {p.Topic.SCIENCE_AND_TECH.value, p.Topic.EDUCATION_AND_JOBS.value},
        )
        self.assertEqual(len(mixtures.profile().candidates), 3)
        batch = next(iter(DataLoader(mixtures[0].torch(), batch_size=2)))
        self.assertEqual(batch["input_ids"].shape[1], 64)
        self.assertTrue((batch["labels"] == -100).any())
        tutorial = snapshot.query(steps=[p.where(p.content_type.label == p.ContentType.TUTORIAL)])
        self.assertEqual(tutorial.profile().output_documents, 1)
        educational = snapshot.query(
            steps=[
                p.where(p.topic.label == p.Topic.SCIENCE_AND_TECH),
                p.where(p.quality.educational_value >= 1.0),
            ]
        )
        self.assertEqual(educational.preview()[0]["source_key"], "science")
        language_mix = snapshot.query().mix(
            domains=p.Language, tokenizer=p.ByteTokenizer(), tokens=8, sequence_length=4
        )
        self.assertEqual(language_mix.weights, [{"en": 1.0}])
        sequence = query.mix(tokenizer=p.ByteTokenizer(), sequence_length=64)[0][0]
        ids = sequence.document_ids()
        joined = snapshot.query(steps=[p.where(p.document_id.is_in(ids))]).preview()
        self.assertEqual({row["id"] for row in joined}, set(ids))
        self.assertTrue(all(query._provenance()[id]["source_key"] for id in ids))
        mix_id = mixtures.id
        self.db.close()

        def fail_provider(
            fields: Sequence[str], docs: Sequence[tuple[str, str, str]]
        ) -> dict[str, dict[str, object]]:
            raise AssertionError(f"recomputed cached enrichment: {fields}")

        with p.PremixDB(storage=self.root, enrichment=fail_provider) as reopened:
            query = reopened.Corpus("c4").query(steps=steps)
            self.assertEqual(
                query.mix(
                    domains=p.Topic,
                    weights=p.RegMix(),
                    n_candidates=3,
                    tokenizer=p.ByteTokenizer(),
                    tokens=32,
                    sequence_length=64,
                ).id,
                mix_id,
            )
            self.assertEqual(query.profile().output_documents, 2)

    def test_capture_limits_preview_pages_and_document_selection_are_deterministic(self) -> None:
        consumed: list[int] = []

        def sources() -> Iterator[p.Source]:
            for i in range(3):
                consumed.append(i)
                yield p.Source(str(i), f"é🌍 document {i}")

        snapshot = self.db.Corpus("pages", sources(), limit=2)
        self.assertEqual(consumed, [0, 1])
        query = snapshot.query()
        page = query.preview(limit=2, max_characters=2)
        self.assertEqual([row["ordinal"] for row in page], [0, 1])
        self.assertEqual([row["text"] for row in page], ["é🌍"] * 2)
        self.assertEqual(query.preview(offset=1, limit=2, max_characters=2), page[1:])
        self.assertTrue(all(row["truncated"] for row in page))
        ids = [str(row["id"]) for row in page]
        chosen = snapshot.query(steps=[p.where(p.document_id.is_in(ids))])
        self.assertEqual(
            chosen.id, snapshot.query(steps=[p.where(p.document_id.is_in(ids[::-1] + ids))]).id
        )
        self.assertEqual({row["id"] for row in chosen.preview(limit=len(ids))}, set(ids))
        self.assertEqual(snapshot.query(steps=[p.where(p.document_id.is_in([]))]).preview(), [])
        self.assertEqual(
            snapshot.query(steps=[p.where(p.document_id.is_in(["ff" * 32]))])
            .profile()
            .output_documents,
            0,
        )
        self.assertEqual(query.preview(offset=100), [])
        self.assertEqual(query.preview(limit=0), [])
        self.assertEqual(query.preview(max_characters=0)[0]["text"], "")
        self.assertEqual(self.db.Corpus("zero", sources(), limit=0).profile().documents, 0)
        self.assertEqual(consumed, [0, 1])
        for options in (
            {"limit": -1},
            {"offset": True},
            {"limit": 1001},
            {"max_characters": 1_000_001},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                query.preview(
                    limit=options.get("limit", 10),
                    offset=options.get("offset", 0),
                    max_characters=options.get("max_characters", 1024),
                )
        with self.assertRaises(TypeError):
            p.document_id.is_in(ids[0])
        with self.assertRaises(ValueError):
            p.document_id.is_in(["bad"])

    def test_read_only_preview_and_selection_match_saved_results(self) -> None:
        snapshot = self.db.Corpus("saved", [p.Source("a", "hello world")])
        query = snapshot.query()
        ids = query.mix(sequence_length=32)[0][0].document_ids()
        selected = snapshot.query(steps=[p.where(p.document_id.is_in(ids))]).wait()
        with p.PremixDB(storage=self.root, read_only=True) as reader:
            self.assertEqual(reader.Corpus("saved").id, snapshot.id)
            self.assertEqual(reader._query(query.id).preview(), query.preview())
            self.assertEqual(reader._query(selected.id).preview(), selected.preview())
            with self.assertRaises(PermissionError):
                reader.Corpus("write", [p.Source("x", "no")])


def test_actual_readme_python_blocks_execute_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)\n```", readme, re.DOTALL)
    assert blocks
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PREMIXDB_STORAGE", str(tmp_path / ".premixdb"))
    with p.PremixDB() as shell_db:
        _shell_banner(shell_db)
        assert shell_db.Corpus("demo").profile().documents == 8
        assert shell_db.Corpus("benchmark").profile().documents == 1
    monkeypatch.chdir(Path(__file__).parents[1])
    monkeypatch.setattr(enrichment, "default_provider", _tutorial_provider)
    with p.PremixDB() as bootstrap:
        namespace: dict[str, object] = {"p": p, "db": bootstrap}
        opened: p.PremixDB | None = None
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
                exec(compile(tree, f"README.md:example-{index + 1}", "exec"), namespace)
                if opened is None:
                    handle = namespace.get("db")
                    assert isinstance(handle, p.PremixDB)
                    opened = handle
        finally:
            if opened is not None:
                opened.close()
    mixtures = namespace["mixtures"]
    assert isinstance(mixtures, p.DataMixture) and len(mixtures) == 1
    batch = namespace["batch"]
    assert isinstance(batch, dict)
    from torch import Tensor

    tokens: object = batch["input_ids"]
    assert isinstance(tokens, Tensor) and tuple(tokens.shape) == (1, 2048)
