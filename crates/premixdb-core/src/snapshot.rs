//! Parallel snapshot ingestion, BLAKE3 document identity, and packed UTF-8 + offset blobs.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use ahash::AHashSet;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::identity::{CanonicalHasher, Digest, blake3_digest, blake3_hex, to_hex};
use crate::store::{MappedBlob, SnapshotRecord, Store};

/// Raw input document for snapshot capture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRecord {
    pub key: String,
    pub text: String,
}

/// Per-document immutable metadata stored alongside packed UTF-8 text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentMeta {
    pub id: String,
    pub corpus_id: String,
    pub source_key: String,
    pub content_hash: String,
    pub byte_len: u64,
    pub char_len: u64,
}

/// Preview record returned for a snapshot or query document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviewDocument {
    pub ordinal: usize,
    pub id: String,
    pub corpus_id: String,
    pub source_key: String,
    pub text: String,
    pub truncated: bool,
    pub bytes: u64,
    pub characters: u64,
}

/// Compute the deterministic 16-byte corpus ID hex string for a corpus name.
pub fn corpus_id_for_name(name: &str) -> Result<String> {
    if name.trim().is_empty() {
        return Err(CoreError::InvalidArgument(
            "corpus name must not be empty".to_string(),
        ));
    }
    let mut h = CanonicalHasher::new("corpus-name/v1");
    h.str(name);
    let digest = h.finish();
    Ok(to_hex(&digest)[..32].to_string())
}

/// Compute a deterministic 32-byte BLAKE3 document ID hex string.
pub fn document_id(corpus_id: &str, source_key: &str, text: &str) -> String {
    let mut h = CanonicalHasher::new("document/v1");
    h.str(corpus_id).str(source_key).str(text);
    to_hex(&h.finish())
}

/// Memory-mapped read-only view of a captured snapshot's documents.
pub struct SnapshotView {
    pub record: SnapshotRecord,
    text_blob: MappedBlob,
    offsets: Vec<u64>,
    pub docs: Vec<DocumentMeta>,
}

impl SnapshotView {
    pub fn load(store: &Store, snapshot_id: &str) -> Result<Self> {
        let record = store
            .get_snapshot(snapshot_id)?
            .ok_or_else(|| CoreError::NotFound(format!("snapshot {snapshot_id} not found")))?;
        let text_blob = store.blobs().get_mmap(&record.text_blob)?;
        let offsets_bytes = store.blobs().get_bytes(&record.offsets_blob)?;
        if offsets_bytes.len() % 8 != 0 {
            return Err(CoreError::Integrity(
                "snapshot offsets blob has invalid length".to_string(),
            ));
        }
        let offsets: Vec<u64> = offsets_bytes
            .chunks_exact(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        let meta_bytes = store.blobs().get_bytes(&record.meta_blob)?;
        let docs: Vec<DocumentMeta> = serde_json::from_slice(&meta_bytes)?;
        if offsets.len() != docs.len() + 1 {
            return Err(CoreError::Integrity(
                "snapshot offsets count does not match document count".to_string(),
            ));
        }
        Ok(Self {
            record,
            text_blob,
            offsets,
            docs,
        })
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Return the zero-copy UTF-8 text slice for document `index`.
    pub fn text(&self, index: usize) -> Result<&str> {
        if index >= self.docs.len() {
            return Err(CoreError::InvalidArgument(format!(
                "document index {index} out of bounds ({})",
                self.docs.len()
            )));
        }
        let start = self.offsets[index] as usize;
        let end = self.offsets[index + 1] as usize;
        let bytes = self.text_blob.as_bytes();
        if end > bytes.len() || start > end {
            return Err(CoreError::Integrity(
                "document byte offsets out of bounds".to_string(),
            ));
        }
        std::str::from_utf8(&bytes[start..end])
            .map_err(|err| CoreError::Integrity(format!("invalid UTF-8 in snapshot blob: {err}")))
    }

    /// Return a paginated preview with Unicode scalar character truncation.
    pub fn preview(
        &self,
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
        if limit == 0 || offset >= self.docs.len() {
            return Ok(Vec::new());
        }
        let end = (offset + limit).min(self.docs.len());
        let mut out = Vec::with_capacity(end - offset);
        for idx in offset..end {
            let meta = &self.docs[idx];
            let full = self.text(idx)?;
            let (snippet, truncated) = truncate_chars(full, max_characters);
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
}

/// Truncate UTF-8 text to at most `max_characters` Unicode scalar values.
pub fn truncate_chars(text: &str, max_characters: usize) -> (String, bool) {
    if max_characters == 0 {
        return (String::new(), !text.is_empty());
    }
    for (count, (byte_idx, _)) in text.char_indices().enumerate() {
        if count == max_characters {
            return (text[..byte_idx].to_string(), true);
        }
    }
    (text.to_string(), false)
}

/// Capture an immutable snapshot into `store` with parallel BLAKE3 hashing and packed UTF-8 blobs.
pub fn capture_snapshot(
    store: &Store,
    corpus_name: &str,
    sources: Vec<SourceRecord>,
    base_snapshot_id: Option<&str>,
) -> Result<SnapshotRecord> {
    if store.is_read_only() {
        return Err(CoreError::ReadOnly(
            "cannot capture snapshots in a read-only session".to_string(),
        ));
    }
    let corpus_id = corpus_id_for_name(corpus_name)?;

    // Validate base snapshot belongs to the same corpus if supplied.
    let mut merged: BTreeMap<String, String> = BTreeMap::new();
    if let Some(base_id) = base_snapshot_id {
        let base_view = SnapshotView::load(store, base_id)?;
        if base_view.record.corpus_id != corpus_id {
            return Err(CoreError::InvalidArgument(
                "base snapshot must belong to the same corpus".to_string(),
            ));
        }
        for (i, doc) in base_view.docs.iter().enumerate() {
            merged.insert(doc.source_key.clone(), base_view.text(i)?.to_string());
        }
    }

    // Validate no empty keys and no duplicate keys in the incoming batch.
    let mut seen_keys = AHashSet::with_capacity(sources.len());
    for src in &sources {
        if src.key.trim().is_empty() {
            return Err(CoreError::InvalidArgument(
                "source key must not be empty".to_string(),
            ));
        }
        if !seen_keys.insert(src.key.as_str()) {
            return Err(CoreError::InvalidArgument(format!(
                "duplicate source key in snapshot capture: {:?}",
                src.key
            )));
        }
    }

    let ordered_sources: Vec<SourceRecord> = if base_snapshot_id.is_some() {
        for src in sources {
            merged.insert(src.key, src.text);
        }
        merged
            .into_iter()
            .map(|(key, text)| SourceRecord { key, text })
            .collect()
    } else {
        // Canonical deterministic ordering by source key (matches PremixDB immutable snapshots).
        let mut sorted = sources;
        sorted.sort_by(|a, b| a.key.cmp(&b.key));
        sorted
    };

    // Parallel per-document BLAKE3 hashing and character/byte counting.
    let computed: Vec<(DocumentMeta, Digest)> = ordered_sources
        .par_iter()
        .map(|src| {
            let content_digest = blake3_digest(src.text.as_bytes());
            let id = document_id(&corpus_id, &src.key, &src.text);
            let meta = DocumentMeta {
                id,
                corpus_id: corpus_id.clone(),
                source_key: src.key.clone(),
                content_hash: to_hex(&content_digest),
                byte_len: src.text.len() as u64,
                char_len: src.text.chars().count() as u64,
            };
            (meta, content_digest)
        })
        .collect();

    let total_bytes: u64 = computed.iter().map(|(m, _)| m.byte_len).sum();
    let total_chars: u64 = computed.iter().map(|(m, _)| m.char_len).sum();

    // Pack UTF-8 text and u64 offsets contiguously.
    let mut packed_text = Vec::with_capacity(total_bytes as usize);
    let mut offsets_bytes = Vec::with_capacity((ordered_sources.len() + 1) * 8);
    offsets_bytes.extend_from_slice(&0u64.to_le_bytes());

    let mut snap_hasher = CanonicalHasher::new("snapshot/v1");
    snap_hasher.str(&corpus_id);
    snap_hasher.u64(ordered_sources.len() as u64);

    let mut docs = Vec::with_capacity(computed.len());
    for (src, (meta, _)) in ordered_sources.iter().zip(computed) {
        packed_text.extend_from_slice(src.text.as_bytes());
        offsets_bytes.extend_from_slice(&(packed_text.len() as u64).to_le_bytes());
        snap_hasher.str(&meta.id);
        docs.push(meta);
    }

    let snapshot_id = to_hex(&snap_hasher.finish());
    let text_blob = store.blobs().put(&packed_text)?;
    let offsets_blob = store.blobs().put(&offsets_bytes)?;
    let meta_json = serde_json::to_vec(&docs)?;
    let meta_blob = store.blobs().put(&meta_json)?;

    let record = SnapshotRecord {
        snapshot_id: snapshot_id.clone(),
        corpus_id: corpus_id.clone(),
        base_snapshot_id: base_snapshot_id.map(str::to_string),
        doc_count: docs.len() as u64,
        total_bytes,
        total_chars,
        text_blob,
        offsets_blob,
        meta_blob,
    };

    store.put_snapshot(&record)?;
    store.upsert_corpus(&corpus_id, corpus_name, Some(&snapshot_id))?;
    Ok(record)
}

/// Read records from a UTF-8 JSONL file (optionally bounded by `limit`).
pub fn read_jsonl_records(
    path: &Path,
    text_column: &str,
    key_column: Option<&str>,
    limit: Option<usize>,
) -> Result<Vec<SourceRecord>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();
    let max = limit.unwrap_or(usize::MAX);
    for (idx, line) in reader.lines().enumerate() {
        if records.len() >= max {
            break;
        }
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(&line)?;
        let obj = value.as_object().ok_or_else(|| {
            CoreError::InvalidArgument(format!("line {} is not a JSON object", idx + 1))
        })?;
        let text = obj
            .get(text_column)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                CoreError::InvalidArgument(format!(
                    "line {} missing string column {text_column:?}",
                    idx + 1
                ))
            })?;
        let key = if let Some(col) = key_column {
            match obj.get(col) {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(serde_json::Value::Number(n)) => n.to_string(),
                _ => {
                    return Err(CoreError::InvalidArgument(format!(
                        "line {} missing key column {col:?}",
                        idx + 1
                    )));
                }
            }
        } else {
            format!("row/{idx:08}")
        };
        records.push(SourceRecord {
            key,
            text: text.to_string(),
        });
    }
    Ok(records)
}

/// Helper computing blake3 hex for arbitrary UTF-8 text.
pub fn content_hash_hex(text: &str) -> String {
    blake3_hex(text.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "premixdb-snap-{name}-{}-{}",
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
    fn capture_idempotent_preview_and_base_inheritance() {
        let dir = temp_dir("capture");
        let store = Store::open(&dir, false).unwrap();

        let s1 = capture_snapshot(
            &store,
            "demo",
            vec![
                SourceRecord {
                    key: "b".into(),
                    text: "é🌍 second".into(),
                },
                SourceRecord {
                    key: "a".into(),
                    text: "first speech".into(),
                },
            ],
            None,
        )
        .unwrap();
        let s1_again = capture_snapshot(
            &store,
            "demo",
            vec![
                SourceRecord {
                    key: "a".into(),
                    text: "first speech".into(),
                },
                SourceRecord {
                    key: "b".into(),
                    text: "é🌍 second".into(),
                },
            ],
            None,
        )
        .unwrap();
        assert_eq!(s1.snapshot_id, s1_again.snapshot_id);
        assert_eq!(s1.doc_count, 2);

        let view = SnapshotView::load(&store, &s1.snapshot_id).unwrap();
        let preview = view.preview(1, 2, 2).unwrap();
        assert_eq!(preview.len(), 1);
        assert_eq!(preview[0].source_key, "b");
        assert_eq!(preview[0].text, "é🌍");
        assert!(preview[0].truncated);

        // Base snapshot update overrides key "a" and keeps key "b".
        let s2 = capture_snapshot(
            &store,
            "demo",
            vec![SourceRecord {
                key: "a".into(),
                text: "updated first".into(),
            }],
            Some(&s1.snapshot_id),
        )
        .unwrap();
        assert_ne!(s1.snapshot_id, s2.snapshot_id);
        let view2 = SnapshotView::load(&store, &s2.snapshot_id).unwrap();
        assert_eq!(view2.text(0).unwrap(), "updated first");
        assert_eq!(view2.text(1).unwrap(), "é🌍 second");

        let _ = fs::remove_dir_all(&dir);
    }
}
