//! Unified embedded Rust execution engine for premixdb.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest as Sha2Digest, Sha256};

use crate::ENGINE_VERSION;
use crate::columns::{
    ColumnData, NumericSummary, filter_document_ids, filter_mask, summarize_numeric,
};
use crate::decontaminate::{ContaminationMatch, decontaminate};
use crate::dedupe::{
    MinHashConfig, exact_document_dedupe, exact_line_dedupe, minhash_lsh_dedupe,
    similarity_cosine_dedupe, similarity_jaccard_dedupe,
};
use crate::error::{CoreError, Result};
use crate::identity::{CanonicalHasher, from_hex, to_hex};
use crate::ir::{
    BoundsSpec, DomainSpec, PackingSpec, QueryPlan, QueryStep, RegMixSpec, SplitsSpec,
};
use crate::mix::{
    SplitName, allocate_tokens, content_split, draw_documents, generate_regmix_candidates,
    validate_weights,
};
use crate::reader::ShardReader;
use crate::snapshot::{
    DocumentMeta, PreviewDocument, SnapshotView, SourceRecord, capture_snapshot, truncate_chars,
};
use crate::stats::{compute_text_stats_batch, stats_to_columns};
use crate::store::{CorpusRecord, DatasetRecord, SnapshotRecord, Store};
use crate::tokenize::{
    CoreTokenizer, PackOccurrence, PackingProfile, SequenceSpan, pack_occurrences,
};

/// Per-step execution summary inside a `QueryProfile`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryStepProfile {
    pub kind: String,
    pub input_documents: u64,
    pub output_documents: u64,
}

/// Summary statistics for a materialized query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryProfile {
    pub input_documents: u64,
    pub output_documents: u64,
    pub output_bytes: u64,
    pub output_characters: u64,
    pub steps: Vec<QueryStepProfile>,
    pub field_summaries: BTreeMap<String, NumericSummary>,
}

/// Persisted result of executing a `QueryPlan`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryExecutionResult {
    pub query_id: String,
    pub snapshot_ids: Vec<String>,
    pub docs: Vec<DocumentMeta>,
    pub texts: Vec<String>,
    /// Original `(snapshot_id, snapshot_ordinal)` for each retained document (for column lookup).
    pub source_ordinals: Vec<(String, usize)>,
    pub profile: QueryProfile,
    pub dropped_duplicates: HashMap<String, String>,
    pub contamination: HashMap<String, Vec<ContaminationMatch>>,
    pub retained_ranges: HashMap<String, Vec<(usize, usize)>>,
}

/// Sequence range `[start, stop)` for a split inside a packed dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitRange {
    pub start: usize,
    pub stop: usize,
}

/// Persisted metadata for a packed dataset across its splits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetMetadata {
    pub dataset_id: String,
    pub query_id: String,
    pub sequence_length: usize,
    pub tokenizer_digest: String,
    pub total_profile: PackingProfile,
    pub split_ranges: BTreeMap<String, SplitRange>,
    pub split_profiles: BTreeMap<String, PackingProfile>,
    pub weights: BTreeMap<String, f64>,
    pub domain_inventory: BTreeMap<String, u64>,
}

/// Specification for planning and packing a mixture over a query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixRequest {
    pub query_id: String,
    pub domains: DomainSpec,
    pub fixed_weights: Option<BTreeMap<String, f64>>,
    pub regmix: Option<RegMixSpec>,
    pub splits: SplitsSpec,
    pub tokens: Option<u64>,
    pub packing: PackingSpec,
    pub bounds: BoundsSpec,
    pub n_candidates: usize,
    pub replacement: bool,
    pub seed: u64,
}

/// Resolved mixture candidate metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixCandidate {
    pub index: usize,
    pub dataset_id: String,
    pub weights: BTreeMap<String, f64>,
    pub token_allocations: BTreeMap<String, u64>,
}

/// Persisted result of planning a mixture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixResult {
    pub mix_id: String,
    pub query_id: String,
    pub domain_inventory: BTreeMap<String, u64>,
    pub population_tokens: u64,
    pub tokens: u64,
    pub pass_through: bool,
    pub candidates: Vec<MixCandidate>,
}

/// Embedded local storage and execution handle for the Rust core.
#[derive(Debug)]
pub struct Engine {
    store: Store,
}

impl Engine {
    /// Open or initialize a local storage root.
    pub fn open(storage_root: impl Into<PathBuf>, read_only: bool) -> Result<Self> {
        let store = Store::open(storage_root, read_only)?;
        Ok(Self { store })
    }

    pub fn storage_root(&self) -> &Path {
        self.store.root()
    }

    pub fn is_read_only(&self) -> bool {
        self.store.is_read_only()
    }

    pub fn engine_version(&self) -> &'static str {
        ENGINE_VERSION
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    // ---- Corpora & Snapshots ----

    pub fn capture_snapshot(
        &self,
        corpus_name: &str,
        sources: Vec<SourceRecord>,
        base_snapshot_id: Option<&str>,
    ) -> Result<SnapshotRecord> {
        capture_snapshot(&self.store, corpus_name, sources, base_snapshot_id)
    }

    pub fn get_corpus(&self, corpus_name: &str) -> Result<Option<CorpusRecord>> {
        self.store.get_corpus_by_name(corpus_name)
    }

    pub fn list_corpora(&self) -> Result<Vec<CorpusRecord>> {
        self.store.list_corpora()
    }

    pub fn get_snapshot_record(&self, snapshot_id: &str) -> Result<SnapshotRecord> {
        self.store
            .get_snapshot(snapshot_id)?
            .ok_or_else(|| CoreError::NotFound(format!("snapshot {snapshot_id} not found")))
    }

    pub fn load_snapshot(&self, snapshot_id: &str) -> Result<SnapshotView> {
        SnapshotView::load(&self.store, snapshot_id)
    }

    pub fn snapshot_preview(
        &self,
        snapshot_id: &str,
        offset: usize,
        limit: usize,
        max_characters: usize,
    ) -> Result<Vec<PreviewDocument>> {
        let view = self.load_snapshot(snapshot_id)?;
        view.preview(offset, limit, max_characters)
    }

    // ---- Enrichment Columns & Packaged Demo Fixture ----

    pub fn save_column(
        &self,
        snapshot_id: &str,
        field_name: &str,
        column: &ColumnData,
    ) -> Result<()> {
        let snap = self.get_snapshot_record(snapshot_id)?;
        if column.len() != snap.doc_count as usize {
            return Err(CoreError::InvalidArgument(format!(
                "column {:?} length {} does not match snapshot document count {}",
                field_name,
                column.len(),
                snap.doc_count
            )));
        }
        column.save(&self.store, snapshot_id, field_name)?;
        Ok(())
    }

    pub fn load_column(&self, snapshot_id: &str, field_name: &str) -> Result<Option<ColumnData>> {
        ColumnData::load(&self.store, snapshot_id, field_name)
    }

    /// Match a snapshot against the packaged `demo-enrichment.json` fixture by UTF-8 SHA-256.
    /// If every document in `snapshot_id` matches a producer's rows, persists its columns
    /// (`quality.*` and/or `weborganizer.topic`) and returns the list of populated field names.
    pub fn apply_demo_enrichment_fixture(
        &self,
        snapshot_id: &str,
        fixture_json: &[u8],
    ) -> Result<Vec<String>> {
        let view = self.load_snapshot(snapshot_id)?;
        if view.is_empty() {
            return Ok(Vec::new());
        }
        let doc_sha256: Vec<String> = (0..view.len())
            .map(|i| {
                let text = view.text(i).unwrap_or("");
                let mut h = Sha256::new();
                h.update(text.as_bytes());
                let bytes = h.finalize();
                let mut hex = String::with_capacity(64);
                for b in bytes {
                    use std::fmt::Write;
                    let _ = write!(&mut hex, "{b:02x}");
                }
                hex
            })
            .collect();

        let parsed: serde_json::Value = serde_json::from_slice(fixture_json)?;
        let producers = parsed
            .get("producers")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                CoreError::InvalidArgument("demo fixture missing producers array".to_string())
            })?;

        let mut populated = Vec::new();
        for producer in producers {
            let Some(rows) = producer.get("rows").and_then(serde_json::Value::as_array) else {
                continue;
            };
            let mut lookup: HashMap<&str, &serde_json::Map<String, serde_json::Value>> =
                HashMap::with_capacity(rows.len());
            for row in rows {
                if let (Some(hash), Some(vals)) = (
                    row.get("text_sha256").and_then(serde_json::Value::as_str),
                    row.get("values").and_then(serde_json::Value::as_object),
                ) {
                    lookup.insert(hash, vals);
                }
            }
            if !doc_sha256.iter().all(|h| lookup.contains_key(h.as_str())) {
                continue;
            }
            let Some(first_vals) = lookup.get(doc_sha256[0].as_str()) else {
                continue;
            };
            let classes_opt: Option<Vec<String>> = producer
                .get("definition")
                .and_then(|d| d.get("classes"))
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                });

            for field_name in first_vals.keys() {
                let sample_val = &first_vals[field_name];
                let col = if sample_val.is_array() {
                    let mut vectors = Vec::with_capacity(doc_sha256.len());
                    let mut width = 0usize;
                    for h in &doc_sha256 {
                        let val = &lookup[h.as_str()][field_name];
                        if let Some(arr) = val.as_array() {
                            let vec: Vec<f64> =
                                arr.iter().filter_map(serde_json::Value::as_f64).collect();
                            width = width.max(vec.len());
                            vectors.push(Some(vec));
                        } else {
                            vectors.push(None);
                        }
                    }
                    let classes = classes_opt.clone().unwrap_or_else(|| {
                        if field_name == "weborganizer.topic" {
                            DEFAULT_TOPICS.iter().map(|s| (*s).to_string()).collect()
                        } else if field_name == "weborganizer.content_type" {
                            DEFAULT_CONTENT_TYPES
                                .iter()
                                .map(|s| (*s).to_string())
                                .collect()
                        } else {
                            Vec::new()
                        }
                    });
                    ColumnData::Vector {
                        width,
                        classes,
                        values: vectors,
                    }
                } else if sample_val.is_string() {
                    let values = doc_sha256
                        .iter()
                        .map(|h| lookup[h.as_str()][field_name].as_str().map(str::to_string))
                        .collect();
                    ColumnData::Text(values)
                } else {
                    let values = doc_sha256
                        .iter()
                        .map(|h| lookup[h.as_str()][field_name].as_f64())
                        .collect();
                    ColumnData::Float64(values)
                };
                self.save_column(snapshot_id, field_name, &col)?;
                populated.push(field_name.clone());
            }
        }
        Ok(populated)
    }

    // ---- Unified Columnar Query Engine ----

    pub fn execute_query(&self, plan: &QueryPlan) -> Result<QueryExecutionResult> {
        if plan.snapshot_ids.is_empty() {
            return Err(CoreError::InvalidArgument(
                "query requires at least one snapshot".to_string(),
            ));
        }
        let query_id = to_hex(&plan.digest()?);
        if let Some((_, result_blob)) = self.store.get_query(&query_id)? {
            let bytes = self.store.blobs().get_bytes(&result_blob)?;
            let cached: QueryExecutionResult = serde_json::from_slice(&bytes)?;
            return Ok(cached);
        }

        // Gather documents across all input snapshots (preserving deterministic snapshot order).
        let mut docs: Vec<DocumentMeta> = Vec::new();
        let mut texts: Vec<String> = Vec::new();
        let mut source_ordinals: Vec<(String, usize)> = Vec::new();
        let mut snap_ranges: Vec<(String, usize, usize)> = Vec::new();

        for snap_id in &plan.snapshot_ids {
            let view = self.load_snapshot(snap_id)?;
            let start = docs.len();
            for i in 0..view.len() {
                docs.push(view.docs[i].clone());
                texts.push(view.text(i)?.to_string());
                source_ordinals.push((snap_id.clone(), i));
            }
            snap_ranges.push((snap_id.clone(), start, docs.len()));
        }

        let input_documents = docs.len() as u64;
        let mut active: RoaringBitmap = (0..docs.len() as u32).collect();
        let mut step_profiles = Vec::new();
        let mut dropped_duplicates = HashMap::new();
        let mut contamination = HashMap::new();
        let mut retained_ranges = HashMap::new();

        // Cache loaded columns aligned across union snapshots.
        let mut loaded_columns: HashMap<String, ColumnData> = HashMap::new();

        for step in &plan.steps {
            let before = active.len();
            match step {
                QueryStep::Filter { expr, projection } => {
                    let col = if is_intrinsic_field(&expr.field) {
                        None
                    } else {
                        self.load_union_column(&snap_ranges, &mut loaded_columns, &expr.field)?
                    };
                    active =
                        filter_mask(&active, &docs, Some(&texts), expr, projection, col.as_ref())?;
                    step_profiles.push(QueryStepProfile {
                        kind: format!("filter:{}", expr.field),
                        input_documents: before,
                        output_documents: active.len(),
                    });
                }
                QueryStep::DocumentIds { ids } => {
                    active = filter_document_ids(&active, &docs, ids);
                    step_profiles.push(QueryStepProfile {
                        kind: "document_ids".to_string(),
                        input_documents: before,
                        output_documents: active.len(),
                    });
                }
                QueryStep::ExactDedupe {
                    order_by,
                    line_level,
                    span_mode,
                } => {
                    for key in order_by {
                        if !is_intrinsic_field(&key.field)
                            && key.field != "bytes"
                            && key.field != "characters"
                            && key.field != "source_key"
                        {
                            let _ = self.load_union_column(
                                &snap_ranges,
                                &mut loaded_columns,
                                &key.field,
                            )?;
                        }
                    }
                    let res = if *line_level {
                        exact_line_dedupe(
                            &active,
                            &docs,
                            &mut texts,
                            order_by,
                            &loaded_columns,
                            *span_mode,
                        )?
                    } else {
                        exact_document_dedupe(&active, &docs, &texts, order_by, &loaded_columns)?
                    };
                    active = res.kept;
                    dropped_duplicates.extend(res.dropped_to_kept);
                    step_profiles.push(QueryStepProfile {
                        kind: if *line_level {
                            "dedupe:line".to_string()
                        } else {
                            "dedupe:document".to_string()
                        },
                        input_documents: before,
                        output_documents: active.len(),
                    });
                }
                QueryStep::IndexedDedupe {
                    index_name,
                    threshold,
                    order_by,
                } => {
                    for key in order_by {
                        if !is_intrinsic_field(&key.field)
                            && key.field != "bytes"
                            && key.field != "characters"
                            && key.field != "source_key"
                        {
                            let _ = self.load_union_column(
                                &snap_ranges,
                                &mut loaded_columns,
                                &key.field,
                            )?;
                        }
                    }
                    let res = if index_name == "dupekit.exact_candidates" {
                        exact_document_dedupe(&active, &docs, &texts, order_by, &loaded_columns)?
                    } else if index_name == "dupekit.lsh" {
                        let thresh = threshold.unwrap_or(0.8);
                        minhash_lsh_dedupe(
                            &active,
                            &docs,
                            &texts,
                            MinHashConfig::default(),
                            thresh,
                            order_by,
                            &loaded_columns,
                        )?
                    } else {
                        return Err(CoreError::InvalidArgument(format!(
                            "unknown dedupe index {index_name:?}"
                        )));
                    };
                    active = res.kept;
                    dropped_duplicates.extend(res.dropped_to_kept);
                    step_profiles.push(QueryStepProfile {
                        kind: format!("indexed_dedupe:{index_name}"),
                        input_documents: before,
                        output_documents: active.len(),
                    });
                }
                QueryStep::SimilarityDedupe {
                    algorithm,
                    threshold,
                    n,
                    embedding_field,
                    order_by,
                } => {
                    for key in order_by {
                        if !is_intrinsic_field(&key.field)
                            && key.field != "bytes"
                            && key.field != "characters"
                            && key.field != "source_key"
                        {
                            let _ = self.load_union_column(
                                &snap_ranges,
                                &mut loaded_columns,
                                &key.field,
                            )?;
                        }
                    }
                    let res = match algorithm.as_str() {
                        "jaccard" => similarity_jaccard_dedupe(
                            &active,
                            &docs,
                            &texts,
                            if *n == 0 { 5 } else { *n },
                            *threshold,
                            order_by,
                            &loaded_columns,
                        )?,
                        "cosine" => {
                            let field = embedding_field.as_deref().ok_or_else(|| {
                                CoreError::InvalidArgument(
                                    "cosine similarity dedupe requires an embedding_field"
                                        .to_string(),
                                )
                            })?;
                            let col = self
                                .load_union_column(&snap_ranges, &mut loaded_columns, field)?
                                .ok_or_else(|| {
                                    CoreError::NotFound(format!(
                                        "embedding column {field:?} not found"
                                    ))
                                })?;
                            let ColumnData::Vector { values, .. } = col else {
                                return Err(CoreError::InvalidArgument(format!(
                                    "column {field:?} is not a vector column"
                                )));
                            };
                            similarity_cosine_dedupe(
                                &active,
                                &docs,
                                &texts,
                                &values,
                                *threshold,
                                order_by,
                                &loaded_columns,
                            )?
                        }
                        other => {
                            return Err(CoreError::InvalidArgument(format!(
                                "unknown similarity dedupe algorithm {other:?}"
                            )));
                        }
                    };
                    active = res.kept;
                    dropped_duplicates.extend(res.dropped_to_kept);
                    step_profiles.push(QueryStepProfile {
                        kind: format!("similarity_dedupe:{algorithm}"),
                        input_documents: before,
                        output_documents: active.len(),
                    });
                }
            }
        }

        if let Some(decontam) = &plan.decontaminate {
            let before = active.len();
            let ref_view = self.load_snapshot(&decontam.reference_snapshot_id)?;
            let ref_texts: Result<Vec<String>> = (0..ref_view.len())
                .map(|i| Ok(ref_view.text(i)?.to_string()))
                .collect();
            let ref_texts = ref_texts?;
            let res = decontaminate(
                &active,
                &docs,
                &mut texts,
                &ref_view.docs,
                &ref_texts,
                decontam.algorithm,
                decontam.granularity,
            )?;
            active = res.kept;
            contamination = res.matches;
            retained_ranges = res.retained_ranges;
            step_profiles.push(QueryStepProfile {
                kind: "decontaminate".to_string(),
                input_documents: before,
                output_documents: active.len(),
            });
        }

        // Compute numeric summaries for all loaded numeric columns plus intrinsic bytes/characters.
        let mut field_summaries = BTreeMap::new();
        let byte_col = ColumnData::Uint64(texts.iter().map(|t| Some(t.len() as u64)).collect());
        let char_col = ColumnData::Uint64(
            texts
                .iter()
                .map(|t| Some(t.chars().count() as u64))
                .collect(),
        );
        field_summaries.insert(
            "text.bytes".to_string(),
            summarize_numeric(&byte_col, &active)?,
        );
        field_summaries.insert(
            "text.characters".to_string(),
            summarize_numeric(&char_col, &active)?,
        );
        for (name, col) in &loaded_columns {
            if matches!(
                col,
                ColumnData::Int64(_) | ColumnData::Uint64(_) | ColumnData::Float64(_)
            ) {
                field_summaries.insert(name.clone(), summarize_numeric(col, &active)?);
            }
        }

        let mut out_docs = Vec::with_capacity(active.len() as usize);
        let mut out_texts = Vec::with_capacity(active.len() as usize);
        let mut out_ordinals = Vec::with_capacity(active.len() as usize);
        let mut output_bytes = 0u64;
        let mut output_characters = 0u64;

        for row in active.iter() {
            let idx = row as usize;
            let text = texts[idx].clone();
            let bytes_len = text.len() as u64;
            let chars_len = text.chars().count() as u64;
            output_bytes += bytes_len;
            output_characters += chars_len;
            let mut meta = docs[idx].clone();
            meta.byte_len = bytes_len;
            meta.char_len = chars_len;
            out_docs.push(meta);
            out_texts.push(text);
            out_ordinals.push(source_ordinals[idx].clone());
        }

        let result = QueryExecutionResult {
            query_id: query_id.clone(),
            snapshot_ids: plan.snapshot_ids.clone(),
            docs: out_docs,
            texts: out_texts,
            source_ordinals: out_ordinals,
            profile: QueryProfile {
                input_documents,
                output_documents: active.len(),
                output_bytes,
                output_characters,
                steps: step_profiles,
                field_summaries,
            },
            dropped_duplicates,
            contamination,
            retained_ranges,
        };

        if !self.store.is_read_only() {
            let plan_json = serde_json::to_string(plan)?;
            let res_bytes = serde_json::to_vec(&result)?;
            let res_blob = self.store.blobs().put(&res_bytes)?;
            self.store.put_query(&query_id, &plan_json, &res_blob)?;
        }

        Ok(result)
    }

    pub fn load_query_result(&self, query_id: &str) -> Result<QueryExecutionResult> {
        let (_, result_blob) = self
            .store
            .get_query(query_id)?
            .ok_or_else(|| CoreError::NotFound(format!("query {query_id} not found")))?;
        let bytes = self.store.blobs().get_bytes(&result_blob)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn query_preview(
        &self,
        query_id: &str,
        offset: usize,
        limit: usize,
        max_characters: usize,
    ) -> Result<Vec<PreviewDocument>> {
        if limit > 1000 {
            return Err(CoreError::InvalidArgument(
                "preview limit must not exceed 1000".to_string(),
            ));
        }
        if max_characters > 1_000_000 {
            return Err(CoreError::InvalidArgument(
                "max_characters must not exceed 1000000".to_string(),
            ));
        }
        let res = self.load_query_result(query_id)?;
        if limit == 0 || offset >= res.docs.len() {
            return Ok(Vec::new());
        }
        let end = (offset + limit).min(res.docs.len());
        let mut out = Vec::with_capacity(end - offset);
        for idx in offset..end {
            let meta = &res.docs[idx];
            let (snippet, truncated) = truncate_chars(&res.texts[idx], max_characters);
            out.push(PreviewDocument {
                ordinal: idx,
                id: meta.id.clone(),
                corpus_id: meta.corpus_id.clone(),
                source_key: meta.source_key.clone(),
                text: snippet,
                truncated,
                bytes: meta.byte_len,
                characters: meta.char_len,
            });
        }
        Ok(out)
    }

    // ---- End-to-End Mixture Planning, Splitting, Tokenization & Packing ----

    pub fn plan_and_pack_mixture(
        &self,
        request: &MixRequest,
        tokenizer: &CoreTokenizer,
    ) -> Result<MixResult> {
        request.splits.validate()?;
        request.packing.validate()?;
        if request.fixed_weights.is_some() && request.regmix.is_some() {
            return Err(CoreError::InvalidArgument(
                "use fixed weights or RegMix, not both".to_string(),
            ));
        }
        if request.n_candidates == 0 || request.n_candidates > 10_000 {
            return Err(CoreError::InvalidArgument(
                "n_candidates must be between 1 and 10000".to_string(),
            ));
        }
        if request.regmix.is_none() && request.n_candidates != 1 {
            return Err(CoreError::InvalidArgument(
                "multiple candidates require RegMix weights".to_string(),
            ));
        }

        let tokenizer_digest = tokenizer.definition_digest();
        let spec_json = serde_json::to_string(request)?;
        let mut mix_hasher = CanonicalHasher::new("mix/v1");
        mix_hasher.str(&spec_json).str(&tokenizer_digest);
        let mix_id = to_hex(&mix_hasher.finish());

        if let Some((_, resolved_json)) = self.store.get_mixture(&mix_id)? {
            let cached: MixResult = serde_json::from_str(&resolved_json)?;
            return Ok(cached);
        }

        let query = self.load_query_result(&request.query_id)?;
        let all_tokens = tokenizer.encode_batch_parallel(&query.texts)?;

        // Partition query documents into train / validation / test by captured content digest.
        let mut split_indices: BTreeMap<&'static str, Vec<usize>> = BTreeMap::new();
        for split in SplitName::ALL {
            split_indices.insert(split.as_str(), Vec::new());
        }
        for (i, doc) in query.docs.iter().enumerate() {
            let content_bytes = from_hex(&doc.content_hash)?;
            let split = content_split(&content_bytes, &request.splits);
            split_indices.get_mut(split.as_str()).unwrap().push(i);
        }

        // Resolve domain labels for training split documents.
        let train_indices = &split_indices["train"];
        let labels = self.resolve_domain_labels(&query, &request.domains)?;

        let mut domain_docs: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut inventory: BTreeMap<String, u64> = BTreeMap::new();
        for &idx in train_indices {
            let label = labels[idx].clone();
            let tok_len = all_tokens[idx].len() as u64;
            *inventory.entry(label.clone()).or_insert(0) += tok_len;
            if tok_len > 0 {
                domain_docs.entry(label).or_default().push(idx);
            }
        }

        let population_tokens: u64 = inventory.values().sum();
        let pass_through =
            request.tokens.is_none() && request.fixed_weights.is_none() && request.regmix.is_none();
        let effective_tokens = request.tokens.unwrap_or(population_tokens);

        let candidate_weights: Vec<BTreeMap<String, f64>> = if pass_through {
            let natural: BTreeMap<String, f64> = inventory
                .iter()
                .map(|(k, &v)| {
                    (
                        k.clone(),
                        if population_tokens > 0 {
                            (v as f64) / (population_tokens as f64)
                        } else {
                            0.0
                        },
                    )
                })
                .collect();
            vec![natural]
        } else if let Some(regmix) = &request.regmix {
            generate_regmix_candidates(
                regmix,
                &inventory,
                &request.bounds,
                effective_tokens,
                request.n_candidates,
                request.replacement,
            )?
        } else if let Some(fixed) = &request.fixed_weights {
            validate_weights(
                fixed,
                &inventory,
                &request.bounds,
                effective_tokens,
                request.replacement,
            )?;
            vec![fixed.clone()]
        } else {
            let natural: BTreeMap<String, f64> = inventory
                .iter()
                .map(|(k, &v)| {
                    (
                        k.clone(),
                        if population_tokens > 0 {
                            (v as f64) / (population_tokens as f64)
                        } else {
                            0.0
                        },
                    )
                })
                .collect();
            validate_weights(
                &natural,
                &inventory,
                &request.bounds,
                effective_tokens,
                request.replacement,
            )?;
            vec![natural]
        };

        let doc_ids: Vec<String> = query.docs.iter().map(|d| d.id.clone()).collect();
        let doc_lengths: Vec<usize> = all_tokens.iter().map(Vec::len).collect();
        let single_domain = inventory.values().filter(|&&v| v > 0).count() == 1;

        let mut candidates = Vec::with_capacity(candidate_weights.len());
        for (cand_idx, weights) in candidate_weights.into_iter().enumerate() {
            let alloc = if pass_through {
                inventory.clone()
            } else {
                allocate_tokens(&weights, effective_tokens)?
            };
            let draw_seed = if single_domain {
                request.seed.wrapping_add(cand_idx as u64)
            } else {
                request.seed
            };

            let mut ds_hasher = CanonicalHasher::new("dataset/v1");
            ds_hasher
                .str(&request.query_id)
                .str(&tokenizer_digest)
                .str(&serde_json::to_string(&request.packing)?)
                .str(&serde_json::to_string(&request.splits)?)
                .str(&serde_json::to_string(&alloc)?)
                .u64(draw_seed)
                .bool(request.replacement)
                .bool(pass_through);
            let dataset_id = to_hex(&ds_hasher.finish());

            if self.store.get_dataset(&dataset_id)?.is_none() {
                let mut concat_tokens_le = Vec::new();
                let mut concat_attention = Vec::new();
                let mut concat_loss = Vec::new();
                let mut concat_spans: Vec<Vec<SequenceSpan>> = Vec::new();
                let mut split_ranges = BTreeMap::new();
                let mut split_profiles = BTreeMap::new();
                let mut total_profile = PackingProfile::default();
                let mut seq_cursor = 0usize;

                for split in SplitName::ALL {
                    let sname = split.as_str();
                    let packed = if split == SplitName::Train && !pass_through {
                        let draws = draw_documents(
                            &domain_docs,
                            &doc_ids,
                            &doc_lengths,
                            &alloc,
                            draw_seed,
                        )?;
                        let occurrences: Vec<PackOccurrence<'_>> = draws
                            .iter()
                            .map(|&(idx, take)| PackOccurrence {
                                doc_ordinal: idx as u32,
                                doc_id: &query.docs[idx].id,
                                corpus_id: &query.docs[idx].corpus_id,
                                stratum: Some(&labels[idx]),
                                byte_len: query.docs[idx].byte_len,
                                char_len: query.docs[idx].char_len,
                                tokens: &all_tokens[idx][..take],
                            })
                            .collect();
                        pack_occurrences(&occurrences, request.packing, alloc.clone())?
                    } else {
                        let idxs = &split_indices[sname];
                        let occurrences: Vec<PackOccurrence<'_>> = idxs
                            .iter()
                            .map(|&idx| PackOccurrence {
                                doc_ordinal: idx as u32,
                                doc_id: &query.docs[idx].id,
                                corpus_id: &query.docs[idx].corpus_id,
                                stratum: Some(&labels[idx]),
                                byte_len: query.docs[idx].byte_len,
                                char_len: query.docs[idx].char_len,
                                tokens: &all_tokens[idx],
                            })
                            .collect();
                        pack_occurrences(&occurrences, request.packing, BTreeMap::new())?
                    };

                    let n_seq = packed.profile.sequences as usize;
                    split_ranges.insert(
                        sname.to_string(),
                        SplitRange {
                            start: seq_cursor,
                            stop: seq_cursor + n_seq,
                        },
                    );
                    seq_cursor += n_seq;

                    merge_profile(&mut total_profile, &packed.profile);
                    split_profiles.insert(sname.to_string(), packed.profile);

                    concat_tokens_le.extend_from_slice(&packed.tokens_le);
                    concat_attention.extend_from_slice(&packed.attention_mask);
                    concat_loss.extend_from_slice(&packed.loss_mask);
                    concat_spans.extend(packed.spans);
                }

                let meta = DatasetMetadata {
                    dataset_id: dataset_id.clone(),
                    query_id: request.query_id.clone(),
                    sequence_length: request.packing.sequence_length,
                    tokenizer_digest: tokenizer_digest.clone(),
                    total_profile,
                    split_ranges,
                    split_profiles,
                    weights: weights.clone(),
                    domain_inventory: inventory.clone(),
                };

                let tokens_blob = self.store.blobs().put(&concat_tokens_le)?;
                let attention_blob = self.store.blobs().put(&concat_attention)?;
                let loss_blob = self.store.blobs().put(&concat_loss)?;
                let spans_bytes = serde_json::to_vec(&concat_spans)?;
                let spans_blob = self.store.blobs().put(&spans_bytes)?;
                let meta_json = serde_json::to_string(&meta)?;

                self.store.put_dataset(&DatasetRecord {
                    dataset_id: dataset_id.clone(),
                    spec_json: spec_json.clone(),
                    meta_json,
                    tokens_blob,
                    attention_blob,
                    loss_blob,
                    spans_blob,
                })?;
            }

            candidates.push(MixCandidate {
                index: cand_idx,
                dataset_id,
                weights,
                token_allocations: alloc,
            });
        }

        let result = MixResult {
            mix_id: mix_id.clone(),
            query_id: request.query_id.clone(),
            domain_inventory: inventory,
            population_tokens,
            tokens: effective_tokens,
            pass_through,
            candidates,
        };
        let resolved_json = serde_json::to_string(&result)?;
        self.store
            .put_mixture(&mix_id, &spec_json, &resolved_json)?;
        Ok(result)
    }

    pub fn dataset_metadata(&self, dataset_id: &str) -> Result<DatasetMetadata> {
        let rec = self
            .store
            .get_dataset(dataset_id)?
            .ok_or_else(|| CoreError::NotFound(format!("dataset {dataset_id} not found")))?;
        Ok(serde_json::from_str(&rec.meta_json)?)
    }

    pub fn open_shard_reader(&self, dataset_id: &str) -> Result<ShardReader> {
        let rec = self
            .store
            .get_dataset(dataset_id)?
            .ok_or_else(|| CoreError::NotFound(format!("dataset {dataset_id} not found")))?;
        let meta: DatasetMetadata = serde_json::from_str(&rec.meta_json)?;
        ShardReader::open(
            self.store.blobs(),
            &rec.tokens_blob,
            &rec.attention_blob,
            &rec.loss_blob,
            meta.sequence_length,
            meta.total_profile.sequences as usize,
        )
    }

    pub fn dataset_spans(&self, dataset_id: &str) -> Result<Vec<Vec<SequenceSpan>>> {
        let rec = self
            .store
            .get_dataset(dataset_id)?
            .ok_or_else(|| CoreError::NotFound(format!("dataset {dataset_id} not found")))?;
        let bytes = self.store.blobs().get_bytes(&rec.spans_blob)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// Compute and persist all 16 native Rust `datatrove.*` text statistics columns for a snapshot.
    pub fn compute_text_stats_columns(&self, snapshot_id: &str) -> Result<()> {
        let view = self.load_snapshot(snapshot_id)?;
        let texts: Result<Vec<String>> = (0..view.len())
            .map(|i| Ok(view.text(i)?.to_string()))
            .collect();
        let stats = compute_text_stats_batch(&texts?);
        let cols = stats_to_columns(&stats);
        for (name, col) in cols {
            if !self.store.is_read_only() {
                self.save_column(snapshot_id, &name, &col)?;
            }
        }
        Ok(())
    }

    fn load_union_column(
        &self,
        snap_ranges: &[(String, usize, usize)],
        cache: &mut HashMap<String, ColumnData>,
        field_name: &str,
    ) -> Result<Option<ColumnData>> {
        if let Some(col) = cache.get(field_name) {
            return Ok(Some(col.clone()));
        }
        let mut per_snap = Vec::with_capacity(snap_ranges.len());
        for (snap_id, _, _) in snap_ranges {
            let col = match self.load_column(snap_id, field_name)? {
                Some(existing) => existing,
                None if field_name.starts_with("datatrove.") => {
                    let view = self.load_snapshot(snap_id)?;
                    let texts: Result<Vec<String>> = (0..view.len())
                        .map(|i| Ok(view.text(i)?.to_string()))
                        .collect();
                    let stats = compute_text_stats_batch(&texts?);
                    let mut cols = stats_to_columns(&stats);
                    if !self.store.is_read_only() {
                        for (name, c) in &cols {
                            self.save_column(snap_id, name, c)?;
                        }
                    }
                    let Some(computed) = cols.remove(field_name) else {
                        return Ok(None);
                    };
                    computed
                }
                None => return Ok(None),
            };
            per_snap.push(col);
        }
        let merged = concat_columns(per_snap)?;
        cache.insert(field_name.to_string(), merged.clone());
        Ok(Some(merged))
    }

    fn resolve_domain_labels(
        &self,
        query: &QueryExecutionResult,
        domains: &DomainSpec,
    ) -> Result<Vec<String>> {
        match domains {
            DomainSpec::CorpusId => Ok(query.docs.iter().map(|d| d.corpus_id.clone()).collect()),
            DomainSpec::ObjectUri => Ok(query.docs.iter().map(|d| d.source_key.clone()).collect()),
            DomainSpec::Assignments(map) => query
                .docs
                .iter()
                .map(|d| {
                    map.get(&d.id).cloned().ok_or_else(|| {
                        CoreError::InvalidArgument(format!(
                            "missing domain assignment for document {}",
                            d.id
                        ))
                    })
                })
                .collect(),
            DomainSpec::ColumnTopClass(field_name) => {
                let mut col_cache: HashMap<&str, Vec<Option<String>>> = HashMap::new();
                for snap_id in &query.snapshot_ids {
                    let col = self.load_column(snap_id, field_name)?.ok_or_else(|| {
                        CoreError::NotFound(format!(
                            "domain column {field_name:?} not computed for snapshot {snap_id}"
                        ))
                    })?;
                    col_cache.insert(snap_id.as_str(), col.top_class_labels()?);
                }
                query
                    .source_ordinals
                    .iter()
                    .map(|(snap_id, ord)| {
                        col_cache[snap_id.as_str()][*ord].clone().ok_or_else(|| {
                            CoreError::InvalidArgument(format!(
                                "missing domain label for document ordinal {ord} in snapshot {snap_id}"
                            ))
                        })
                    })
                    .collect()
            }
        }
    }
}

fn is_intrinsic_field(name: &str) -> bool {
    matches!(
        name,
        "text.bytes" | "text.characters" | "object.uri" | "source.corpus_id"
    )
}

fn concat_columns(cols: Vec<ColumnData>) -> Result<ColumnData> {
    let mut iter = cols.into_iter();
    let Some(first) = iter.next() else {
        return Ok(ColumnData::Float64(Vec::new()));
    };
    match first {
        ColumnData::Int64(mut out) => {
            for c in iter {
                let ColumnData::Int64(v) = c else {
                    return Err(CoreError::InvalidArgument("mismatched column types".into()));
                };
                out.extend(v);
            }
            Ok(ColumnData::Int64(out))
        }
        ColumnData::Uint64(mut out) => {
            for c in iter {
                let ColumnData::Uint64(v) = c else {
                    return Err(CoreError::InvalidArgument("mismatched column types".into()));
                };
                out.extend(v);
            }
            Ok(ColumnData::Uint64(out))
        }
        ColumnData::Float64(mut out) => {
            for c in iter {
                let ColumnData::Float64(v) = c else {
                    return Err(CoreError::InvalidArgument("mismatched column types".into()));
                };
                out.extend(v);
            }
            Ok(ColumnData::Float64(out))
        }
        ColumnData::Bool(mut out) => {
            for c in iter {
                let ColumnData::Bool(v) = c else {
                    return Err(CoreError::InvalidArgument("mismatched column types".into()));
                };
                out.extend(v);
            }
            Ok(ColumnData::Bool(out))
        }
        ColumnData::Text(mut out) => {
            for c in iter {
                let ColumnData::Text(v) = c else {
                    return Err(CoreError::InvalidArgument("mismatched column types".into()));
                };
                out.extend(v);
            }
            Ok(ColumnData::Text(out))
        }
        ColumnData::Vector {
            width,
            classes,
            mut values,
        } => {
            for c in iter {
                let ColumnData::Vector { values: v, .. } = c else {
                    return Err(CoreError::InvalidArgument("mismatched column types".into()));
                };
                values.extend(v);
            }
            Ok(ColumnData::Vector {
                width,
                classes,
                values,
            })
        }
    }
}

fn merge_profile(total: &mut PackingProfile, part: &PackingProfile) {
    total.source_documents += part.source_documents;
    total.source_content_bytes += part.source_content_bytes;
    total.source_characters += part.source_characters;
    total.document_occurrences += part.document_occurrences;
    total.planned_content_tokens += part.planned_content_tokens;
    total.content_tokens += part.content_tokens;
    total.separator_tokens += part.separator_tokens;
    total.dropped_tokens += part.dropped_tokens;
    total.padding_tokens += part.padding_tokens;
    total.sequences += part.sequences;
    total.output_tokens += part.output_tokens;
    total.boundary_crossing_sequences += part.boundary_crossing_sequences;
    for (k, &v) in &part.source_tokens {
        *total.source_tokens.entry(k.clone()).or_insert(0) += v;
    }
    for (k, &v) in &part.stratum_tokens {
        *total.stratum_tokens.entry(k.clone()).or_insert(0) += v;
    }
    for (k, &v) in &part.planned_stratum_tokens {
        *total.planned_stratum_tokens.entry(k.clone()).or_insert(0) += v;
    }
    for (&k, &v) in &part.documents_per_sequence {
        *total.documents_per_sequence.entry(k).or_insert(0) += v;
    }
}

const DEFAULT_TOPICS: &[&str] = &[
    "Adult",
    "Art & Design",
    "Software Dev.",
    "Crime & Law",
    "Education & Jobs",
    "Hardware",
    "Entertainment",
    "Social Life",
    "Fashion & Beauty",
    "Finance & Business",
    "Food & Dining",
    "Games",
    "Health",
    "History",
    "Home & Hobbies",
    "Industrial",
    "Literature",
    "Politics",
    "Religion",
    "Science & Tech.",
    "Software",
    "Sports & Fitness",
    "Transportation",
    "Travel",
];

const DEFAULT_CONTENT_TYPES: &[&str] = &[
    "Academic Writing",
    "Content Listing",
    "Creative Writing",
    "Customer Support",
    "Comment Section",
    "FAQ",
    "Truncated",
    "Knowledge Article",
    "Legal Notices",
    "Listicle",
    "News Article",
    "Nonfiction Writing",
    "About (Org.)",
    "News (Org.)",
    "About (Pers.)",
    "Personal Blog",
    "Product Page",
    "Q&A Forum",
    "Spam / Ads",
    "Structured Data",
    "Documentation",
    "Audio Transcript",
    "Tutorial",
    "User Review",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columns::FieldProjection;
    use crate::decontaminate::{DecontaminateAlgorithm, DecontaminateSpec, RemovalUnit};
    use crate::ir::{ComparisonOp, FilterExpr, ScalarValue};
    use std::fs;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "premixdb-engine-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn open_writable_creates_directory_and_reopens_read_only() {
        let base = temp_dir("open");
        let storage = base.join("store");

        assert!(Engine::open(&storage, true).is_err());

        let writable = Engine::open(&storage, false).unwrap();
        assert_eq!(writable.storage_root(), storage.as_path());
        assert!(!writable.is_read_only());
        assert_eq!(writable.engine_version(), ENGINE_VERSION);

        let ro = Engine::open(&storage, true).unwrap();
        assert!(ro.is_read_only());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn rejects_empty_path() {
        assert!(Engine::open("", false).is_err());
    }

    #[test]
    fn full_readme_vertical_slice_runs_end_to_end_in_rust() {
        let base = temp_dir("readme-vertical-slice");
        let engine = Engine::open(&base, false).unwrap();

        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/premixdb/data");
        let shakespeare = fs::read_to_string(data_dir.join("tiny_shakespeare.txt")).unwrap();
        let blocks: Vec<&str> = shakespeare.split("\n\n").collect();
        let demo_speeches = [9usize, 13, 15, 16, 17, 22, 23, 5385];
        let demo_sources: Vec<SourceRecord> = demo_speeches
            .iter()
            .map(|&i| SourceRecord {
                key: format!("speech/{i:04}"),
                text: format!("{}\n\n", blocks[i]),
            })
            .collect();

        let bench_text = fs::read_to_string(data_dir.join("benchmark.jsonl")).unwrap();
        let bench_sources: Vec<SourceRecord> = bench_text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).unwrap();
                SourceRecord {
                    key: v["id"].as_str().unwrap().to_string(),
                    text: v["text"].as_str().unwrap().to_string(),
                }
            })
            .collect();

        let demo_snap = engine.capture_snapshot("demo", demo_sources, None).unwrap();
        let bench_snap = engine
            .capture_snapshot("benchmark", bench_sources, None)
            .unwrap();
        assert_eq!(demo_snap.doc_count, 8);
        assert_eq!(bench_snap.doc_count, 1);

        let fixture_bytes = fs::read(data_dir.join("demo-enrichment.json")).unwrap();
        let populated = engine
            .apply_demo_enrichment_fixture(&demo_snap.snapshot_id, &fixture_bytes)
            .unwrap();
        assert!(populated.contains(&"quality.writing_style".to_string()));
        assert!(populated.contains(&"weborganizer.topic".to_string()));

        let plan = QueryPlan {
            snapshot_ids: vec![demo_snap.snapshot_id.clone()],
            steps: vec![
                QueryStep::Filter {
                    expr: FilterExpr {
                        field: "text.characters".into(),
                        op: ComparisonOp::Ge,
                        value: ScalarValue::Int(100),
                    },
                    projection: FieldProjection::Identity,
                },
                QueryStep::ExactDedupe {
                    order_by: vec![],
                    line_level: false,
                    span_mode: false,
                },
                QueryStep::Filter {
                    expr: FilterExpr {
                        field: "quality.writing_style".into(),
                        op: ComparisonOp::Ge,
                        value: ScalarValue::Float(0.8),
                    },
                    projection: FieldProjection::Identity,
                },
            ],
            decontaminate: Some(DecontaminateSpec {
                reference_snapshot_id: bench_snap.snapshot_id.clone(),
                algorithm: DecontaminateAlgorithm::WordNgram(13),
                granularity: RemovalUnit::Document,
            }),
        };

        let query = engine.execute_query(&plan).unwrap();
        // 8 demo speeches -> 1 overlaps benchmark at 13-word threshold, 1 is < 100 chars or low quality
        assert!(query.profile.output_documents > 0);
        assert!(query.profile.output_documents < 8);
        assert!(!query.contamination.is_empty());

        let gpt2_bytes = fs::read(data_dir.join("gpt2-tokenizer.json")).unwrap();
        let tokenizer = CoreTokenizer::from_hf_json_bytes(&gpt2_bytes).unwrap();
        let eos = tokenizer.token_to_id("<|endoftext|>").unwrap();
        assert_eq!(eos, 50256);

        let mix_req = MixRequest {
            query_id: query.query_id.clone(),
            domains: DomainSpec::ColumnTopClass("weborganizer.topic".into()),
            fixed_weights: None,
            regmix: Some(RegMixSpec::default()),
            splits: SplitsSpec {
                train: 0.9,
                validation: 0.05,
                test: 0.05,
                seed: 0,
            },
            tokens: Some(3),
            packing: PackingSpec {
                sequence_length: 2048,
                separator: Some(eos),
                pad_token: Some(eos),
            },
            bounds: BoundsSpec::default(),
            n_candidates: 1,
            replacement: false,
            seed: 0,
        };

        let mix = engine.plan_and_pack_mixture(&mix_req, &tokenizer).unwrap();
        assert_eq!(mix.candidates.len(), 1);
        let ds_id = &mix.candidates[0].dataset_id;
        let meta = engine.dataset_metadata(ds_id).unwrap();
        let train_range = meta.split_ranges["train"];
        assert_eq!(train_range.stop - train_range.start, 1);

        let reader = engine.open_shard_reader(ds_id).unwrap();
        let tok_bytes = reader.sequence_token_bytes(train_range.start).unwrap();
        let mask_bytes = reader.sequence_attention_bytes(train_range.start).unwrap();
        assert_eq!(tok_bytes.len(), 2048 * 4);
        assert_eq!(mask_bytes.len(), 2048);
        let train_profile = &meta.split_profiles["train"];
        assert_eq!(train_profile.content_tokens, 3);
        assert!(train_profile.separator_tokens >= 1);
        let active_sum: usize = mask_bytes.iter().map(|&b| usize::from(b)).sum();
        assert_eq!(
            active_sum as u64,
            train_profile.content_tokens + train_profile.separator_tokens
        );

        let _ = fs::remove_dir_all(&base);
    }
}
