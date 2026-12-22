use pyo3::exceptions::{PyFileNotFoundError, PyIOError, PyPermissionError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use premixdb_core::{CoreError, ENGINE_VERSION, Engine as CoreEngine};

fn to_py_err(error: CoreError) -> PyErr {
    match error {
        CoreError::InvalidArgument(msg) | CoreError::Integrity(msg) => PyValueError::new_err(msg),
        CoreError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        CoreError::ReadOnly(msg) => PyPermissionError::new_err(msg),
        CoreError::Io(err) => PyIOError::new_err(err.to_string()),
    }
}

/// Return the Rust core engine schema version.
#[pyfunction]
fn engine_version() -> &'static str {
    ENGINE_VERSION
}

/// Compute the 32-byte BLAKE3 digest of `data` without holding the GIL.
#[pyfunction]
fn blake3_digest<'py>(py: Python<'py>, data: &[u8]) -> Bound<'py, PyBytes> {
    let digest = py.allow_threads(|| premixdb_core::blake3_digest(data));
    PyBytes::new(py, &digest)
}

/// Compute the lowercase hex BLAKE3 digest of `data` without holding the GIL.
#[pyfunction]
fn blake3_hex(py: Python<'_>, data: &[u8]) -> String {
    py.allow_threads(|| premixdb_core::blake3_hex(data))
}

/// Python-visible handle to the embedded Rust core engine.
#[pyclass(name = "Engine")]
struct PyEngine {
    inner: CoreEngine,
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (storage, *, read_only=false))]
    fn new(py: Python<'_>, storage: String, read_only: bool) -> PyResult<Self> {
        let inner = py
            .allow_threads(|| CoreEngine::open(storage, read_only))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn storage(&self) -> String {
        self.inner.storage_root().to_string_lossy().into_owned()
    }

    #[getter]
    fn read_only(&self) -> bool {
        self.inner.is_read_only()
    }

    #[getter]
    fn engine_version(&self) -> &'static str {
        self.inner.engine_version()
    }

    fn __repr__(&self) -> String {
        format!(
            "Engine(storage={:?}, read_only={})",
            self.inner.storage_root(),
            self.inner.is_read_only()
        )
    }
}

#[pymodule]
fn _premixdb_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("ENGINE_VERSION", ENGINE_VERSION)?;
    module.add_function(wrap_pyfunction!(engine_version, module)?)?;
    module.add_function(wrap_pyfunction!(blake3_digest, module)?)?;
    module.add_function(wrap_pyfunction!(blake3_hex, module)?)?;
    module.add_class::<PyEngine>()?;
    Ok(())
}
