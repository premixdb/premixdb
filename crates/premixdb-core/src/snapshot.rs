//! Parallel snapshot ingestion, BLAKE3 document identity, and flat binary mmap blobs.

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

const META_MAGIC: &[u8; 8] = b"PMXMETA1";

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

fn write_string_section<'a, I>(buf: &mut Vec<u8>, strings: I, count: usize)
where
    I: Iterator<Item = &'a str> + Clone,
{
    let total_bytes: u64 = strings.clone().map(|s| s.len() as u64).sum();
    buf.extend_from_slice(&total_bytes.to_le_bytes());
    buf.reserve((count + 1) * 8 + total_bytes as usize);
    let mut cursor = 0u64;
    buf.extend_from_slice(&0u64.to_le_bytes());
    for s in strings.clone() {
        cursor += s.len() as u64;
        buf.extend_from_slice(&cursor.to_le_bytes());
    }
    for s in strings {
        buf.extend_from_slice(s.as_bytes());
    }
}

/// Encode per-document metadata into the flat binary `PMXMETA1` layout for zero-copy mmap access.
pub fn encode_meta_binary(docs: &[DocumentMeta]) -> Vec<u8> {
    let count = docs.len();
    let count_u32 = u32::try_from(count).expect("snapshot document count exceeds u32::MAX");
    let mut buf = Vec::with_capacity(12 + count * 16);
    buf.extend_from_slice(META_MAGIC);
    buf.extend_from_slice(&count_u32.to_le_bytes());
    for doc in docs {
        buf.extend_from_slice(&doc.byte_len.to_le_bytes());
    }
    for doc in docs {
        buf.extend_from_slice(&doc.char_len.to_le_bytes());
    }
    write_string_section(&mut buf, docs.iter().map(|d| d.id.as_str()), count);
    write_string_section(&mut buf, docs.iter().map(|d| d.corpus_id.as_str()), count);
    write_string_section(&mut buf, docs.iter().map(|d| d.source_key.as_str()), count);
    write_string_section(
        &mut buf,
        docs.iter().map(|d| d.content_hash.as_str()),
        count,
    );
    buf
}

#[derive(Debug, Clone, Copy)]
struct StringSectionOffsets {
    offsets_start: usize,
    data_start: usize,
    data_len: usize,
}

fn parse_string_section(
    bytes: &[u8],
    pos: &mut usize,
    count: usize,
) -> Result<StringSectionOffsets> {
    if *pos + 8 > bytes.len() {
        return Err(CoreError::Integrity(
            "unexpected EOF in snapshot metadata string section header".to_string(),
        ));
    }
    let data_len = u64::from_le_bytes(bytes[*pos..*pos + 8].try_into().unwrap()) as usize;
    *pos += 8;
    let offsets_bytes = (count + 1)
        .checked_mul(8)
        .ok_or_else(|| CoreError::Integrity("snapshot metadata offset overflow".into()))?;
    let offsets_start = *pos;
    if offsets_start + offsets_bytes + data_len > bytes.len() {
        return Err(CoreError::Integrity(
            "truncated snapshot metadata string section".to_string(),
        ));
    }
    let data_start = offsets_start + offsets_bytes;
    *pos = data_start + data_len;
    Ok(StringSectionOffsets {
        offsets_start,
        data_start,
        data_len,
    })
}

enum MetaBacking {
    Mapped(MappedBlob),
    Owned(Vec<u8>),
}

impl MetaBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mapped(b) => b.as_bytes(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Zero-copy mmap view over snapshot document metadata (`byte_len`, `char_len`, IDs, keys).
/// Opens only `meta_blob` — never touches the packed UTF-8 text blob.
pub struct SnapshotMetaView {
    pub record: SnapshotRecord,
    backing: MetaBacking,
    count: usize,
    byte_lens_start: usize,
    char_lens_start: usize,
    ids: StringSectionOffsets,
    corpus_ids: StringSectionOffsets,
    source_keys: StringSectionOffsets,
    content_hashes: StringSectionOffsets,
}

impl SnapshotMetaView {
    pub fn load(store: &Store, snapshot_id: &str) -> Result<Self> {
        let record = store
            .get_snapshot(snapshot_id)?
            .ok_or_else(|| CoreError::NotFound(format!("snapshot {snapshot_id} not found")))?;
        let blob = store.blobs().get_mmap(&record.meta_blob)?;
        Self::from_record_and_blob(record, blob)
    }

    fn from_record_and_blob(record: SnapshotRecord, blob: MappedBlob) -> Result<Self> {
        let backing = if blob.as_bytes().len() >= META_MAGIC.len()
            && &blob.as_bytes()[..META_MAGIC.len()] == META_MAGIC
        {
            MetaBacking::Mapped(blob)
        } else {
            // Backward compatibility for legacy JSON meta blobs.
            let docs: Vec<DocumentMeta> = serde_json::from_slice(blob.as_bytes())?;
            MetaBacking::Owned(encode_meta_binary(&docs))
        };

        let bytes = backing.as_bytes();
        if bytes.len() < 12 {
            return Err(CoreError::Integrity("truncated snapshot metadata".into()));
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if count as u64 != record.doc_count {
            return Err(CoreError::Integrity(
                "snapshot metadata count does not match catalog doc_count".into(),
            ));
        }
        let mut pos = 12usize;
        let u64_section_len = count
            .checked_mul(8)
            .ok_or_else(|| CoreError::Integrity("snapshot metadata size overflow".into()))?;
        let byte_lens_start = pos;
        pos += u64_section_len;
        let char_lens_start = pos;
        pos += u64_section_len;
        if pos > bytes.len() {
            return Err(CoreError::Integrity(
                "truncated snapshot metadata lengths".into(),
            ));
        }
        let ids = parse_string_section(bytes, &mut pos, count)?;
        let corpus_ids = parse_string_section(bytes, &mut pos, count)?;
        let source_keys = parse_string_section(bytes, &mut pos, count)?;
        let content_hashes = parse_string_section(bytes, &mut pos, count)?;
        if pos != bytes.len() {
            return Err(CoreError::Integrity(
                "trailing bytes in snapshot metadata blob".into(),
            ));
        }

        Ok(Self {
            record,
            backing,
            count,
            byte_lens_start,
            char_lens_start,
            ids,
            corpus_ids,
            source_keys,
            content_hashes,
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Contiguous little-endian `u64` byte lengths directly in mmap.
    #[inline]
    pub fn byte_lens_le(&self) -> &[u8] {
        let end = self.byte_lens_start + self.count * 8;
        &self.backing.as_bytes()[self.byte_lens_start..end]
    }

    /// Contiguous little-endian `u64` character lengths directly in mmap.
    #[inline]
    pub fn char_lens_le(&self) -> &[u8] {
        let end = self.char_lens_start + self.count * 8;
        &self.backing.as_bytes()[self.char_lens_start..end]
    }

    #[inline]
    pub fn byte_len(&self, index: usize) -> u64 {
        let off = self.byte_lens_start + index * 8;
        u64::from_le_bytes(self.backing.as_bytes()[off..off + 8].try_into().unwrap())
    }

    #[inline]
    pub fn char_len(&self, index: usize) -> u64 {
        let off = self.char_lens_start + index * 8;
        u64::from_le_bytes(self.backing.as_bytes()[off..off + 8].try_into().unwrap())
    }

    #[inline]
    fn get_str(&self, sec: StringSectionOffsets, index: usize) -> Result<&str> {
        let bytes = self.backing.as_bytes();
        let o0 = sec.offsets_start + index * 8;
        let start = u64::from_le_bytes(bytes[o0..o0 + 8].try_into().unwrap()) as usize;
        let end = u64::from_le_bytes(bytes[o0 + 8..o0 + 16].try_into().unwrap()) as usize;
        if end > sec.data_len || start > end {
            return Err(CoreError::Integrity(
                "snapshot metadata string offsets out of bounds".into(),
            ));
        }
        std::str::from_utf8(&bytes[sec.data_start + start..sec.data_start + end])
            .map_err(|err| CoreError::Integrity(format!("invalid UTF-8 in snapshot meta: {err}")))
    }

    pub fn id(&self, index: usize) -> Result<&str> {
        self.get_str(self.ids, index)
    }

    pub fn corpus_id(&self, index: usize) -> Result<&str> {
        self.get_str(self.corpus_ids, index)
    }

    pub fn source_key(&self, index: usize) -> Result<&str> {
        self.get_str(self.source_keys, index)
    }

    pub fn content_hash(&self, index: usize) -> Result<&str> {
        self.get_str(self.content_hashes, index)
    }

    pub fn doc_meta(&self, index: usize) -> Result<DocumentMeta> {
        Ok(DocumentMeta {
            id: self.id(index)?.to_string(),
            corpus_id: self.corpus_id(index)?.to_string(),
            source_key: self.source_key(index)?.to_string(),
            content_hash: self.content_hash(index)?.to_string(),
            byte_len: self.byte_len(index),
            char_len: self.char_len(index),
        })
    }

    pub fn to_docs_vec(&self) -> Result<Vec<DocumentMeta>> {
        let mut out = Vec::with_capacity(self.count);
        for i in 0..self.count {
            out.push(self.doc_meta(i)?);
        }
        Ok(out)
    }
}

/// Memory-mapped read-only view of a captured snapshot's documents and metadata.
pub struct SnapshotView {
    pub record: SnapshotRecord,
    pub meta: SnapshotMetaView,
    text_blob: MappedBlob,
    offsets_blob: MappedBlob,
}

impl SnapshotView {
    pub fn load(store: &Store, snapshot_id: &str) -> Result<Self> {
        let meta = SnapshotMetaView::load(store, snapshot_id)?;
        let record = meta.record.clone();
        let text_blob = store.blobs().get_mmap(&record.text_blob)?;
        let offsets_blob = store.blobs().get_mmap(&record.offsets_blob)?;
        if offsets_blob.len() != (meta.len() + 1) * 8 {
            return Err(CoreError::Integrity(
                "snapshot offsets count does not match document count".to_string(),
            ));
        }
        Ok(Self {
            record,
            meta,
            text_blob,
            offsets_blob,
        })
    }

    pub fn len(&self) -> usize {
        self.meta.len()
    }

    pub fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    pub fn doc_meta(&self, index: usize) -> Result<DocumentMeta> {
        self.meta.doc_meta(index)
    }

    /// Return the zero-copy UTF-8 text slice for document `index`.
    pub fn text(&self, index: usize) -> Result<&str> {
        if index >= self.meta.len() {
            return Err(CoreError::InvalidArgument(format!(
                "document index {index} out of bounds ({})",
                self.meta.len()
            )));
        }
        let off_bytes = self.offsets_blob.as_bytes();
        let o0 = index * 8;
        let start = u64::from_le_bytes(off_bytes[o0..o0 + 8].try_into().unwrap()) as usize;
        let end = u64::from_le_bytes(off_bytes[o0 + 8..o0 + 16].try_into().unwrap()) as usize;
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
        if limit == 0 || offset >= self.len() {
            return Ok(Vec::new());
        }
        let end = (offset + limit).min(self.len());
        let mut out = Vec::with_capacity(end - offset);
        for idx in offset..end {
            let full = self.text(idx)?;
            let (snippet, truncated) = truncate_chars(full, max_characters);
            out.push(PreviewDocument {
                ordinal: idx,
                id: self.meta.id(idx)?.to_string(),
                corpus_id: self.meta.corpus_id(idx)?.to_string(),
                source_key: self.meta.source_key(idx)?.to_string(),
                text: snippet,
                truncated,
                bytes: self.meta.byte_len(idx),
                characters: self.meta.char_len(idx),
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

/// Capture an immutable snapshot into `store` with parallel BLAKE3 hashing and flat binary blobs.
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
        for i in 0..base_view.len() {
            merged.insert(
                base_view.meta.source_key(i)?.to_string(),
                base_view.text(i)?.to_string(),
            );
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
    let meta_bin = encode_meta_binary(&docs);
    let meta_blob = store.blobs().put(&meta_bin)?;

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

        // Verify zero-copy metadata view without loading text blob.
        let meta_view = SnapshotMetaView::load(&store, &s1.snapshot_id).unwrap();
        assert_eq!(meta_view.len(), 2);
        assert_eq!(meta_view.source_key(0).unwrap(), "a");
        assert_eq!(meta_view.source_key(1).unwrap(), "b");
        assert_eq!(meta_view.char_len(1), "é🌍 second".chars().count() as u64);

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
