# Development

Prerequisites: Python 3.12+, Rust 1.85+ (`cargo`, `rustfmt`, `clippy`), and `uv` 0.12.20+.

Run the checkout with `make shell` (`uvx --from . premixdb shell`). `make install` installs it as an editable tool so `premixdb shell` follows local changes.

The interactive shell loads PyTorch and prepares the bundled demo corpora before showing its prompt. Library clients load optional dependencies (`torch`, `transformers`, `datasets`) lazily.

```bash
make sync
make rust-check
make lint
make typecheck
uv run --no-sync pytest tests/test_cli.py
```

| Command | Check |
| --- | --- |
| `make shell` | Run the local checkout through `uvx` |
| `make install` | Install the local CLI as an editable tool |
| `make sync` | Install locked development dependencies and compile `_premixdb_core` via `maturin` |
| `make check` | Run Rust checks, Python lint, typecheck, full tests, and example verification |
| `make rust-develop` | Build and install the Rust PyO3 extension into the active venv |
| `make rust-test` | Run Cargo workspace unit tests (`cargo test --workspace`) |
| `make rust-lint` | Run `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` |
| `make rust-check` | Run Rust lint, unit tests, PyO3 build, and Rust smoke/dedupe tests |
| `make lint` | Ruff lint and format checks |
| `make format` | Format both Rust (`cargo fmt`) and Python (`ruff format`) files |
| `make typecheck` | `ty` across `src/premixdb`, `examples`, and `tests` |
| `make test` | Fast tests with bounded fixtures |
| `make test-all` | Fast tests plus integration checks |
| `make integration` | Package, example, and process checks |
| `make verify-examples` | Verify `README.md` and every numbered tutorial & recipe script end-to-end |
| `make coverage` | All non-benchmark tests with branch coverage (80% minimum) |
| `make build` | Fresh wheel (`maturin` PEP 517), sdist, and `twine check --strict` in `reports/dist` |
| `make publish` | Build, validate, and upload to PyPI (`UV_PUBLISH_TOKEN`) |
| `make audit` | Audit locked runtime dependencies with `pip-audit` |
| `make benchmark` | Run the 100k-document Rust core benchmark (`scripts/benchmark_rust_core.py`) |

`make check` runs the full quality suite. There are no commit or push hooks.

Create a [PyPI API token](https://pypi.org/help/#apitoken), then set `UV_PUBLISH_TOKEN` locally before `make publish`. The target checks for the token before building, ignores `UV_PUBLISH_USERNAME` and `UV_PUBLISH_PASSWORD`, and validates fresh distributions before uploading.

## Testing & Typing Conventions

* `pytest` defaults to fast tests (`-m 'not integration and not performance'`). Use `-m integration` for integration checks or `-m 'not performance'` for the complete behavioral + example suite.
* Use `pytest -n 0` for serial runs and debugging.
* Use concrete types, bounded generics, and protocols in Python. Ruff rejects `typing.Any` and missing annotations; `ty` checks assignments, returns, yields, and generic arguments. Keep [`src/premixdb/_premixdb_core.pyi`](../src/premixdb/_premixdb_core.pyi) synchronized with [`crates/premixdb-py/src/lib.rs`](../crates/premixdb-py/src/lib.rs).
* `premixdb-core` forbids `unsafe` code (`#![deny(unsafe_code)]`, with narrowly scoped `#[allow(unsafe_code)]` only for read-only `Mmap::map` on immutable content-addressed blobs).
* See [architecture](architecture.md) for crate/module responsibilities and import boundaries enforced by [`tests/test_architecture.py`](../tests/test_architecture.py).
