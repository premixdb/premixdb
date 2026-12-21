"""Smoke tests for the Phase 1 Rust workspace and PyO3 extension bindings."""

from __future__ import annotations

from pathlib import Path

import pytest
from blake3 import blake3

try:
    import _premixdb_core
except ModuleNotFoundError:
    pytest.skip(
        "build the Rust extension first with `make rust-develop`",
        allow_module_level=True,
    )


def test_engine_version_and_blake3_parity() -> None:
    assert _premixdb_core.engine_version() == _premixdb_core.ENGINE_VERSION
    assert _premixdb_core.ENGINE_VERSION.startswith("0.1.3-rust-")

    payload = b"premixdb rust core phase 1"
    expected = blake3(payload)
    assert _premixdb_core.blake3_digest(payload) == expected.digest()
    assert _premixdb_core.blake3_hex(payload) == expected.hexdigest()


def test_engine_open_writable_and_read_only(tmp_path: Path) -> None:
    storage = tmp_path / "rust-store"

    with pytest.raises(FileNotFoundError):
        _premixdb_core.Engine(str(storage), read_only=True)

    writable = _premixdb_core.Engine(str(storage))
    assert Path(writable.storage) == storage
    assert writable.read_only is False
    assert writable.engine_version == _premixdb_core.ENGINE_VERSION
    assert storage.is_dir()

    reopened = _premixdb_core.Engine(str(storage), read_only=True)
    assert reopened.read_only is True
    assert Path(reopened.storage) == storage

    with pytest.raises(ValueError):
        _premixdb_core.Engine("")
