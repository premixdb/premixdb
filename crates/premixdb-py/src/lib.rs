use std::collections::HashMap;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::Arc;

use pyo3::exceptions::{
    PyBufferError, PyFileNotFoundError, PyIOError, PyPermissionError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use premixdb_core::columns::ColumnData;
use premixdb_core::dedupe::{
    MinHashConfig, compute_minhash_lsh_evidence, cosine_edges as core_cosine_edges,
    greedy_csr_dedupe, jaccard_edges as core_jaccard_edges,
    minhash_lsh_candidates as core_minhash_lsh_candidates,
};
use premixdb_core::engine::MixRequest;
use premixdb_core::ir::QueryPlan;
use premixdb_core::snapshot::{SourceRecord, corpus_id_for_name, read_jsonl_records};
use premixdb_core::stats::{c4_filter_batch, compute_text_stats_batch, gopher_filter_batch};
use premixdb_core::{
    CoreError, CoreTokenizer, ENGINE_VERSION, Engine as CoreEngine, ProgressEvent, ShardReader,
};

fn to_py_err(error: CoreError) -> PyErr {
    match error {
        CoreError::InvalidArgument(msg) | CoreError::Integrity(msg) | CoreError::Tokenizer(msg) => {
            PyValueError::new_err(msg)
        }
        CoreError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        CoreError::ReadOnly(msg) => PyPermissionError::new_err(msg),
        CoreError::Io(err) => PyIOError::new_err(err.to_string()),
        CoreError::Database(err) => PyIOError::new_err(err.to_string()),
        CoreError::Serialization(err) => PyValueError::new_err(err.to_string()),
    }
}

type BoxedProgressCallback = Box<dyn Fn(&ProgressEvent) + Send + Sync>;

fn make_progress_bridge(cb: Option<Py<PyAny>>) -> Option<BoxedProgressCallback> {
    cb.map(|py_cb| -> BoxedProgressCallback {
        Box::new(move |ev: &ProgressEvent| {
            Python::with_gil(|py| {
                let _ = py_cb.call1(
                    py,
                    (
                        ev.stage.as_str(),
                        ev.completed,
                        ev.total,
                        ev.message.as_str(),
                    ),
                );
            });
        })
    })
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

/// Six-round BLAKE3 Feistel permutation with cycle-walking.
#[pyfunction]
fn feistel_permutation(index: u64, count: u64, seed: u64) -> u64 {
    premixdb_core::feistel_permutation(index, count, seed)
}

/// Deterministic corpus ID hex string for a corpus name.
#[pyfunction]
fn corpus_id(name: &str) -> PyResult<String> {
    corpus_id_for_name(name).map_err(to_py_err)
}

#[derive(Clone, Copy)]
enum ShardChannel {
    Tokens,
    Attention,
    Loss,
}

/// Zero-copy read-only Python buffer view backed directly by an `Arc<ShardReader>` mmap.
#[pyclass(name = "MmapBufferView")]
struct PyMmapBufferView {
    reader: Arc<ShardReader>,
    channel: ShardChannel,
    start_seq: usize,
    stop_seq: usize,
    buf_len: ffi::Py_ssize_t,
    buf_itemsize: ffi::Py_ssize_t,
}

impl PyMmapBufferView {
    fn new(
        reader: Arc<ShardReader>,
        channel: ShardChannel,
        start_seq: usize,
        stop_seq: usize,
    ) -> PyResult<Self> {
        let len = match channel {
            ShardChannel::Tokens => reader
                .window_token_bytes(start_seq, stop_seq)
                .map_err(to_py_err)?
                .len(),
            ShardChannel::Attention => reader
                .window_attention_bytes(start_seq, stop_seq)
                .map_err(to_py_err)?
                .len(),
            ShardChannel::Loss => reader
                .window_loss_bytes(start_seq, stop_seq)
                .map_err(to_py_err)?
                .len(),
        };
        Ok(Self {
            reader,
            channel,
            start_seq,
            stop_seq,
            buf_len: len as ffi::Py_ssize_t,
            buf_itemsize: 1,
        })
    }

    fn as_slice(&self) -> PyResult<&[u8]> {
        match self.channel {
            ShardChannel::Tokens => self
                .reader
                .window_token_bytes(self.start_seq, self.stop_seq)
                .map_err(to_py_err),
            ShardChannel::Attention => self
                .reader
                .window_attention_bytes(self.start_seq, self.stop_seq)
                .map_err(to_py_err),
            ShardChannel::Loss => self
                .reader
                .window_loss_bytes(self.start_seq, self.stop_seq)
                .map_err(to_py_err),
        }
    }
}

#[pymethods]
impl PyMmapBufferView {
    fn __len__(&self) -> usize {
        self.buf_len as usize
    }

    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyValueError::new_err("null Py_buffer pointer"));
        }
        if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("MmapBufferView is read-only"));
        }
        let slice = slf.as_slice()?;
        let ptr = if slice.is_empty() {
            std::ptr::dangling::<u8>() as *mut c_void
        } else {
            slice.as_ptr() as *mut c_void
        };
        let shape_ptr = (&raw const slf.buf_len) as *mut ffi::Py_ssize_t;
        let strides_ptr = (&raw const slf.buf_itemsize) as *mut ffi::Py_ssize_t;
        let len = slf.buf_len;
        // SAFETY: `view` is non-null; `slf.into_ptr()` transfers an owned Python reference
        // keeping `PyMmapBufferView` and its `Arc<ShardReader>` mmap pinned and alive until
        // Python releases the buffer; `readonly = 1` prevents writes to the mmap.
        unsafe {
            (*view).obj = slf.into_ptr();
            (*view).buf = ptr;
            (*view).len = len;
            (*view).readonly = 1;
            (*view).itemsize = 1;
            (*view).format = if (flags & ffi::PyBUF_FORMAT) == ffi::PyBUF_FORMAT {
                c"B".as_ptr() as *mut c_char
            } else {
                std::ptr::null_mut()
            };
            (*view).ndim = 1;
            (*view).shape = if (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND {
                shape_ptr
            } else {
                std::ptr::null_mut()
            };
            (*view).strides = if (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES {
                strides_ptr
            } else {
                std::ptr::null_mut()
            };
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}
}

/// Zero-copy mmap shard reader exposed to Python for PyTorch DataLoader reads.
#[pyclass(name = "ShardReader")]
struct PyShardReader {
    inner: Arc<ShardReader>,
}

#[pymethods]
impl PyShardReader {
    #[getter]
    fn sequence_length(&self) -> usize {
        self.inner.sequence_length()
    }

    #[getter]
    fn num_sequences(&self) -> usize {
        self.inner.num_sequences()
    }

    fn sequence_token_view(&self, ordinal: usize) -> PyResult<PyMmapBufferView> {
        PyMmapBufferView::new(
            Arc::clone(&self.inner),
            ShardChannel::Tokens,
            ordinal,
            ordinal + 1,
        )
    }

    fn sequence_attention_view(&self, ordinal: usize) -> PyResult<PyMmapBufferView> {
        PyMmapBufferView::new(
            Arc::clone(&self.inner),
            ShardChannel::Attention,
            ordinal,
            ordinal + 1,
        )
    }

    fn sequence_loss_view(&self, ordinal: usize) -> PyResult<PyMmapBufferView> {
        PyMmapBufferView::new(
            Arc::clone(&self.inner),
            ShardChannel::Loss,
            ordinal,
            ordinal + 1,
        )
    }

    fn window_token_view(&self, start: usize, stop: usize) -> PyResult<PyMmapBufferView> {
        PyMmapBufferView::new(Arc::clone(&self.inner), ShardChannel::Tokens, start, stop)
    }

    fn window_attention_view(&self, start: usize, stop: usize) -> PyResult<PyMmapBufferView> {
        PyMmapBufferView::new(
            Arc::clone(&self.inner),
            ShardChannel::Attention,
            start,
            stop,
        )
    }

    fn window_loss_view(&self, start: usize, stop: usize) -> PyResult<PyMmapBufferView> {
        PyMmapBufferView::new(Arc::clone(&self.inner), ShardChannel::Loss, start, stop)
    }

    fn sequence_token_bytes<'py>(
        &self,
        py: Python<'py>,
        ordinal: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .sequence_token_bytes(ordinal)
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, bytes))
    }

    fn sequence_attention_bytes<'py>(
        &self,
        py: Python<'py>,
        ordinal: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .sequence_attention_bytes(ordinal)
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, bytes))
    }

    fn sequence_loss_bytes<'py>(
        &self,
        py: Python<'py>,
        ordinal: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.sequence_loss_bytes(ordinal).map_err(to_py_err)?;
        Ok(PyBytes::new(py, bytes))
    }

    fn window_token_bytes<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .window_token_bytes(start, stop)
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, bytes))
    }

    fn window_attention_bytes<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .window_attention_bytes(start, stop)
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, bytes))
    }

    fn window_loss_bytes<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .window_loss_bytes(start, stop)
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, bytes))
    }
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

    #[pyo3(signature = (corpus_name, sources, *, base_snapshot_id=None, progress_callback=None))]
    fn capture_snapshot(
        &self,
        py: Python<'_>,
        corpus_name: String,
        sources: Vec<(String, String)>,
        base_snapshot_id: Option<String>,
        progress_callback: Option<Py<PyAny>>,
    ) -> PyResult<String> {
        let bridge = make_progress_bridge(progress_callback);
        py.allow_threads(|| {
            let records: Vec<SourceRecord> = sources
                .into_iter()
                .map(|(key, text)| SourceRecord { key, text })
                .collect();
            let cb = bridge.as_deref();
            let rec = self.inner.capture_snapshot_with_progress(
                &corpus_name,
                records,
                base_snapshot_id.as_deref(),
                cb,
            )?;
            serde_json::to_string(&rec).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (corpus_name, path, *, text_column="text", key_column=None, limit=None, base_snapshot_id=None, progress_callback=None))]
    #[allow(clippy::too_many_arguments)]
    fn capture_jsonl(
        &self,
        py: Python<'_>,
        corpus_name: String,
        path: String,
        text_column: &str,
        key_column: Option<String>,
        limit: Option<usize>,
        base_snapshot_id: Option<String>,
        progress_callback: Option<Py<PyAny>>,
    ) -> PyResult<String> {
        let text_col = text_column.to_string();
        let bridge = make_progress_bridge(progress_callback);
        py.allow_threads(|| {
            let records =
                read_jsonl_records(Path::new(&path), &text_col, key_column.as_deref(), limit)?;
            let cb = bridge.as_deref();
            let rec = self.inner.capture_snapshot_with_progress(
                &corpus_name,
                records,
                base_snapshot_id.as_deref(),
                cb,
            )?;
            serde_json::to_string(&rec).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn get_corpus(&self, py: Python<'_>, corpus_name: String) -> PyResult<Option<String>> {
        py.allow_threads(|| match self.inner.get_corpus(&corpus_name)? {
            Some(rec) => Ok(Some(serde_json::to_string(&rec)?)),
            None => Ok(None),
        })
        .map_err(to_py_err)
    }

    fn list_corpora(&self, py: Python<'_>) -> PyResult<String> {
        py.allow_threads(|| {
            let list = self.inner.list_corpora()?;
            serde_json::to_string(&list).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn get_snapshot(&self, py: Python<'_>, snapshot_id: String) -> PyResult<String> {
        py.allow_threads(|| {
            let rec = self.inner.get_snapshot_record(&snapshot_id)?;
            serde_json::to_string(&rec).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (snapshot_id, *, offset=0, limit=3, max_characters=1024))]
    fn snapshot_preview(
        &self,
        py: Python<'_>,
        snapshot_id: String,
        offset: usize,
        limit: usize,
        max_characters: usize,
    ) -> PyResult<String> {
        py.allow_threads(|| {
            let rows = self
                .inner
                .snapshot_preview(&snapshot_id, offset, limit, max_characters)?;
            serde_json::to_string(&rows).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn snapshot_documents(
        &self,
        py: Python<'_>,
        snapshot_id: String,
    ) -> PyResult<Vec<(String, String, String)>> {
        py.allow_threads(|| {
            let view = self.inner.load_snapshot(&snapshot_id)?;
            let mut out = Vec::with_capacity(view.len());
            for i in 0..view.len() {
                out.push((
                    view.meta.id(i)?.to_string(),
                    view.meta.source_key(i)?.to_string(),
                    view.text(i)?.to_string(),
                ));
            }
            Ok(out)
        })
        .map_err(to_py_err)
    }

    fn save_column_json(
        &self,
        py: Python<'_>,
        snapshot_id: String,
        field_name: String,
        column_json: String,
    ) -> PyResult<()> {
        py.allow_threads(|| {
            let col: ColumnData = serde_json::from_str(&column_json)?;
            self.inner.save_column(&snapshot_id, &field_name, &col)
        })
        .map_err(to_py_err)
    }

    fn has_column(
        &self,
        py: Python<'_>,
        snapshot_id: String,
        field_name: String,
    ) -> PyResult<bool> {
        py.allow_threads(|| {
            Ok(self
                .inner
                .store()
                .get_column(&snapshot_id, &field_name)?
                .is_some())
        })
        .map_err(to_py_err)
    }

    fn apply_demo_enrichment_fixture(
        &self,
        py: Python<'_>,
        snapshot_id: String,
        fixture_bytes: &[u8],
    ) -> PyResult<Vec<String>> {
        let owned = fixture_bytes.to_vec();
        py.allow_threads(|| {
            self.inner
                .apply_demo_enrichment_fixture(&snapshot_id, &owned)
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (plan_json, *, progress_callback=None))]
    fn execute_query_json(
        &self,
        py: Python<'_>,
        plan_json: String,
        progress_callback: Option<Py<PyAny>>,
    ) -> PyResult<String> {
        let bridge = make_progress_bridge(progress_callback);
        py.allow_threads(|| {
            let plan: QueryPlan = serde_json::from_str(&plan_json)?;
            let stored = self
                .inner
                .execute_query_with_progress(&plan, bridge.as_deref())?;
            serde_json::to_string(&stored.summary()).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn load_query_json(&self, py: Python<'_>, query_id: String) -> PyResult<String> {
        py.allow_threads(|| {
            let summary = self.inner.load_query_summary(&query_id)?;
            serde_json::to_string(&summary).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn query_provenance_json(&self, py: Python<'_>, query_id: String) -> PyResult<String> {
        py.allow_threads(|| {
            let prov = self.inner.query_provenance(&query_id)?;
            let mapped: HashMap<String, serde_json::Value> = prov
                .into_iter()
                .map(|(id, (source_key, corpus_id))| {
                    (
                        id,
                        serde_json::json!({ "source_key": source_key, "corpus_id": corpus_id }),
                    )
                })
                .collect();
            serde_json::to_string(&mapped).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (query_id, *, offset=0, limit=3, max_characters=1024))]
    fn query_preview(
        &self,
        py: Python<'_>,
        query_id: String,
        offset: usize,
        limit: usize,
        max_characters: usize,
    ) -> PyResult<String> {
        py.allow_threads(|| {
            let rows = self
                .inner
                .query_preview(&query_id, offset, limit, max_characters)?;
            serde_json::to_string(&rows).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (request_json, *, tokenizer_json=None, progress_callback=None))]
    fn plan_and_pack_mixture_json(
        &self,
        py: Python<'_>,
        request_json: String,
        tokenizer_json: Option<&[u8]>,
        progress_callback: Option<Py<PyAny>>,
    ) -> PyResult<String> {
        let tok_bytes = tokenizer_json.map(|b| b.to_vec());
        let bridge = make_progress_bridge(progress_callback);
        py.allow_threads(|| {
            let req: MixRequest = serde_json::from_str(&request_json)?;
            let tokenizer = match tok_bytes {
                Some(ref data) => CoreTokenizer::from_hf_json_bytes(data)?,
                None => CoreTokenizer::byte(),
            };
            let res = self.inner.plan_and_pack_mixture_with_progress(
                &req,
                &tokenizer,
                bridge.as_deref(),
            )?;
            serde_json::to_string(&res).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn dataset_metadata_json(&self, py: Python<'_>, dataset_id: String) -> PyResult<String> {
        py.allow_threads(|| {
            let meta = self.inner.dataset_metadata(&dataset_id)?;
            serde_json::to_string(&meta).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn dataset_spans_json(&self, py: Python<'_>, dataset_id: String) -> PyResult<String> {
        py.allow_threads(|| {
            let spans = self.inner.dataset_spans(&dataset_id)?;
            serde_json::to_string(&spans).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn sequence_token_ranges_json(
        &self,
        py: Python<'_>,
        dataset_id: String,
        ordinal: usize,
    ) -> PyResult<String> {
        py.allow_threads(|| {
            let ranges = self.inner.sequence_token_ranges(&dataset_id, ordinal)?;
            serde_json::to_string(&ranges).map_err(CoreError::from)
        })
        .map_err(to_py_err)
    }

    fn decode_dataset_tokens(
        &self,
        py: Python<'_>,
        dataset_id: String,
        tokens: Vec<u32>,
    ) -> PyResult<String> {
        py.allow_threads(|| self.inner.decode_dataset_tokens(&dataset_id, &tokens))
            .map_err(to_py_err)
    }

    fn open_shard_reader(&self, py: Python<'_>, dataset_id: String) -> PyResult<PyShardReader> {
        let reader = py
            .allow_threads(|| self.inner.open_shard_reader(&dataset_id))
            .map_err(to_py_err)?;
        Ok(PyShardReader {
            inner: Arc::new(reader),
        })
    }

    #[pyo3(signature = (tokens, *, tokenizer_json=None))]
    fn decode_tokens(
        &self,
        py: Python<'_>,
        tokens: Vec<u32>,
        tokenizer_json: Option<&[u8]>,
    ) -> PyResult<String> {
        let tok_bytes = tokenizer_json.map(|b| b.to_vec());
        py.allow_threads(|| {
            let tokenizer = match tok_bytes {
                Some(ref data) => CoreTokenizer::from_hf_json_bytes(data)?,
                None => CoreTokenizer::byte(),
            };
            tokenizer.decode(&tokens)
        })
        .map_err(to_py_err)
    }

    fn token_to_id(
        &self,
        py: Python<'_>,
        token: String,
        tokenizer_json: &[u8],
    ) -> PyResult<Option<u32>> {
        let owned = tokenizer_json.to_vec();
        py.allow_threads(|| {
            let tokenizer = CoreTokenizer::from_hf_json_bytes(&owned)?;
            Ok(tokenizer.token_to_id(&token))
        })
        .map_err(to_py_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "Engine(storage={:?}, read_only={})",
            self.inner.storage_root(),
            self.inner.is_read_only()
        )
    }
}

/// Compute all 16 `datatrove.*` text & word statistics in parallel in Rust (returns JSON list).
#[pyfunction]
fn compute_text_stats_json(py: Python<'_>, texts: Vec<String>) -> PyResult<String> {
    py.allow_threads(|| {
        let stats = compute_text_stats_batch(&texts);
        serde_json::to_string(&stats).map_err(CoreError::from)
    })
    .map_err(to_py_err)
}

/// Compute BLAKE3 exact hash + MinHash signatures + LSH band buckets in parallel in Rust.
#[pyfunction]
#[pyo3(signature = (texts, *, num_perms=128, num_bands=16, ngram_size=5, seed=42))]
fn compute_minhash_lsh_json(
    py: Python<'_>,
    texts: Vec<String>,
    num_perms: usize,
    num_bands: usize,
    ngram_size: usize,
    seed: u64,
) -> PyResult<String> {
    let config = MinHashConfig {
        num_perms,
        num_bands,
        ngram_size,
        seed,
    };
    py.allow_threads(|| {
        let evidence = compute_minhash_lsh_evidence(&texts, config)?;
        serde_json::to_string(&evidence).map_err(CoreError::from)
    })
    .map_err(to_py_err)
}

/// Discover LSH candidate pairs `(a, b)` sharing at least one MinHash band bucket.
#[pyfunction]
#[pyo3(signature = (texts, *, num_perms=128, num_bands=16, ngram_size=5, seed=42))]
fn minhash_lsh_candidates(
    py: Python<'_>,
    texts: Vec<String>,
    num_perms: usize,
    num_bands: usize,
    ngram_size: usize,
    seed: u64,
) -> PyResult<Vec<(u32, u32)>> {
    let config = MinHashConfig {
        num_perms,
        num_bands,
        ngram_size,
        seed,
    };
    py.allow_threads(|| core_minhash_lsh_candidates(&texts, config))
        .map_err(to_py_err)
}

/// Compute verified word n-gram Jaccard edges `(a, b)` with `score >= threshold`.
#[pyfunction]
#[pyo3(signature = (texts, *, n=5, threshold=0.8, candidates=None))]
fn jaccard_edges(
    py: Python<'_>,
    texts: Vec<String>,
    n: usize,
    threshold: f64,
    candidates: Option<Vec<(u32, u32)>>,
) -> PyResult<Vec<(u32, u32)>> {
    py.allow_threads(|| core_jaccard_edges(&texts, n, threshold, candidates.as_deref()))
        .map_err(to_py_err)
}

/// Compute verified cosine similarity edges `(a, b)` with `cosine >= threshold`.
#[pyfunction]
#[pyo3(signature = (vectors, *, threshold=0.9))]
fn cosine_edges(
    py: Python<'_>,
    vectors: Vec<Option<Vec<f64>>>,
    threshold: f64,
) -> PyResult<Vec<(u32, u32)>> {
    py.allow_threads(|| core_cosine_edges(&vectors, threshold))
        .map_err(to_py_err)
}

/// Run O(V + E) CSR adjacency-list greedy deduplication in `order`.
#[pyfunction]
fn greedy_dedupe(
    py: Python<'_>,
    num_docs: usize,
    edges: Vec<(u32, u32)>,
    order: Vec<u32>,
) -> (Vec<u32>, HashMap<u32, u32>) {
    py.allow_threads(|| greedy_csr_dedupe(num_docs, &edges, &order))
}

/// Apply MassiveWeb/Gopher quality + repetition heuristics in parallel in Rust.
#[pyfunction]
fn gopher_filter_texts(py: Python<'_>, texts: Vec<String>) -> Vec<bool> {
    py.allow_threads(|| gopher_filter_batch(&texts))
}

/// Apply T5/C4 line cleaning & sentence/word filters in parallel in Rust.
#[pyfunction]
#[pyo3(signature = (texts, *, min_num_sentences=3, min_words_per_line=5, badwords_pattern=None))]
fn c4_filter_texts(
    py: Python<'_>,
    texts: Vec<String>,
    min_num_sentences: usize,
    min_words_per_line: usize,
    badwords_pattern: Option<String>,
) -> PyResult<Vec<Option<String>>> {
    py.allow_threads(|| {
        c4_filter_batch(
            &texts,
            min_num_sentences,
            min_words_per_line,
            badwords_pattern.as_deref(),
        )
    })
    .map_err(PyValueError::new_err)
}

#[pymodule]
fn _premixdb_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("ENGINE_VERSION", ENGINE_VERSION)?;
    module.add_function(wrap_pyfunction!(engine_version, module)?)?;
    module.add_function(wrap_pyfunction!(blake3_digest, module)?)?;
    module.add_function(wrap_pyfunction!(blake3_hex, module)?)?;
    module.add_function(wrap_pyfunction!(feistel_permutation, module)?)?;
    module.add_function(wrap_pyfunction!(corpus_id, module)?)?;
    module.add_function(wrap_pyfunction!(compute_text_stats_json, module)?)?;
    module.add_function(wrap_pyfunction!(compute_minhash_lsh_json, module)?)?;
    module.add_function(wrap_pyfunction!(minhash_lsh_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(jaccard_edges, module)?)?;
    module.add_function(wrap_pyfunction!(cosine_edges, module)?)?;
    module.add_function(wrap_pyfunction!(greedy_dedupe, module)?)?;
    module.add_function(wrap_pyfunction!(gopher_filter_texts, module)?)?;
    module.add_function(wrap_pyfunction!(c4_filter_texts, module)?)?;
    module.add_class::<PyMmapBufferView>()?;
    module.add_class::<PyShardReader>()?;
    module.add_class::<PyEngine>()?;
    Ok(())
}
