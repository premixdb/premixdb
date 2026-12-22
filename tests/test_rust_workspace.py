"""Smoke tests for the Rust workspace and PyO3 extension bindings."""

from __future__ import annotations

from pathlib import Path

import pytest

from premixdb import _premixdb_core

# Official BLAKE3 test vector for empty input b"".
_BLAKE3_EMPTY_HEX = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"


def test_engine_version_and_blake3_vectors() -> None:
    assert _premixdb_core.engine_version() == _premixdb_core.ENGINE_VERSION
    assert _premixdb_core.ENGINE_VERSION.startswith("0.1.3-rust-")

    assert _premixdb_core.blake3_hex(b"") == _BLAKE3_EMPTY_HEX
    assert _premixdb_core.blake3_digest(b"") == bytes.fromhex(_BLAKE3_EMPTY_HEX)

    payload = b"premixdb rust core phase 4"
    digest = _premixdb_core.blake3_digest(payload)
    assert len(digest) == 32
    assert _premixdb_core.blake3_hex(payload) == digest.hex()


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
