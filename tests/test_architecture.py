"""Verify the thin Phase 4 Python UX architecture and zero legacy dependencies."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "src/premixdb"

_REMOVED_LEGACY_PACKAGES = {
    "google",
    "protobuf",
    "blake3",
    "pyroaring",
    "fasteners",
    "datatrove",
    "spacy",
    "dupekit",
    "pyarrow",
    "tldextract",
    "fsspec",
}


def test_python_package_is_thin_ux_layer() -> None:
    py_files = sorted(p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py"))
    assert py_files == [
        "__init__.py",
        "__main__.py",
        "cli.py",
        "db.py",
        "enrichment.py",
        "expr.py",
        "torch.py",
        "version.py",
    ]


@pytest.mark.parametrize(
    ("module_file", "forbidden"),
    [
        ("expr.py", {"db", "cli", "enrichment", "torch"}),
        ("torch.py", {"db", "cli", "enrichment", "expr"}),
        ("enrichment.py", {"db", "cli", "torch"}),
        ("db.py", {"cli"}),
    ],
)
def test_thin_layer_import_boundaries(module_file: str, forbidden: set[str]) -> None:
    path = PACKAGE / module_file
    tree = ast.parse(path.read_text(encoding="utf-8"))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imports = [f"{module}.{alias.name}" if module else alias.name for alias in node.names]
        else:
            continue
        for name in imports:
            parts = name.split(".")
            if parts[0] in _REMOVED_LEGACY_PACKAGES:
                violations.append(f"{module_file}:{node.lineno}: removed legacy import {name}")
            if len(parts) >= 2 and parts[0] == "premixdb" and parts[1] in forbidden:
                violations.append(f"{module_file}:{node.lineno}: forbidden layer import {name}")
    assert not violations, "\n".join(violations)


def test_public_import_does_not_eagerly_import_torch_or_transformers(tmp_path: Path) -> None:
    # Use a fresh interpreter so test collection cannot mask eager imports.
    storage = tmp_path / "ro-store"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys

BLOCKED = {"torch", "transformers", "datasets", "sentence_transformers", "IPython"}

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED:
            raise AssertionError("unexpected eager optional import: " + fullname)

sys.meta_path.insert(0, BlockOptional())
import premixdb as p

with p.PremixDB(storage=sys.argv[1]) as db:
    assert list(db.Corpus.list()) == []
with p.PremixDB(storage=sys.argv[1], read_only=True) as db:
    assert list(db.Corpus.list()) == []
""",
            str(storage),
        ],
        check=True,
    )
