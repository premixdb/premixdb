//! Streaming exact document, line, and case-sensitive Unicode word n-gram decontamination.

use std::collections::{HashMap, VecDeque};

use ahash::AHashMap;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::snapshot::DocumentMeta;

/// Decontamination matching unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecontaminateAlgorithm {
    Document,
    Line,
    WordNgram(usize),
}

impl Default for DecontaminateAlgorithm {
    fn default() -> Self {
        Self::WordNgram(13)
    }
}

/// Decontamination removal granularity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RemovalUnit {
    #[default]
    Document,
    Span,
}

/// Decontamination policy specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecontaminateSpec {
    pub reference_snapshot_id: String,
    pub algorithm: DecontaminateAlgorithm,
    pub granularity: RemovalUnit,
}

/// Witness match locating contaminated bytes in both candidate and reference documents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContaminationMatch {
    pub start: usize,
    pub end: usize,
    pub reference: String,
    pub reference_start: usize,
    pub reference_end: usize,
}

/// Result of running decontamination over an active document set.
#[derive(Debug, Clone)]
pub struct DecontaminateResult {
    pub kept: RoaringBitmap,
    pub matches: HashMap<String, Vec<ContaminationMatch>>,
    pub retained_ranges: HashMap<String, Vec<(usize, usize)>>,
}

/// Extract case-sensitive Unicode whitespace-delimited N-word n-grams and their UTF-8 byte spans.
/// Matches Python's `re.finditer(r"\S+", text)` semantics exactly.
pub fn word_ngram_ranges(text: &str, n: usize) -> Vec<(String, usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let mut words: VecDeque<(&str, usize, usize)> = VecDeque::with_capacity(n);
    let mut out = Vec::new();
    let mut word_start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(start) = word_start.take() {
                push_word(&mut words, &mut out, &text[start..idx], start, idx, n);
            }
        } else if word_start.is_none() {
            word_start = Some(idx);
        }
    }
    if let Some(start) = word_start {
        push_word(&mut words, &mut out, &text[start..], start, text.len(), n);
    }
    out
}

fn push_word<'a>(
    words: &mut VecDeque<(&'a str, usize, usize)>,
    out: &mut Vec<(String, usize, usize)>,
    word: &'a str,
    start: usize,
    end: usize,
    n: usize,
) {
    if words.len() == n {
        words.pop_front();
    }
    words.push_back((word, start, end));
    if words.len() == n {
        let mut key = String::new();
        for (i, &(w, _, _)) in words.iter().enumerate() {
            if i > 0 {
                key.push('\0');
            }
            key.push_str(w);
        }
        let span_start = words.front().unwrap().1;
        let span_end = words.back().unwrap().2;
        out.push((key, span_start, span_end));
    }
}

fn extract_units(text: &str, algorithm: DecontaminateAlgorithm) -> Vec<(String, usize, usize)> {
    match algorithm {
        DecontaminateAlgorithm::Document => vec![(text.to_string(), 0, text.len())],
        DecontaminateAlgorithm::Line => {
            let mut out = Vec::new();
            let mut start = 0usize;
            for line in text.split('\n') {
                if !line.is_empty() {
                    out.push((line.to_string(), start, start + line.len()));
                }
                start += line.len() + 1;
            }
            out
        }
        DecontaminateAlgorithm::WordNgram(n) => word_ngram_ranges(text, n),
    }
}

/// Coalesce overlapping or adjacent half-open intervals `[start, end)`.
pub fn coalesce_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            if end > last.1 {
                last.1 = end;
            }
        } else {
            merged.push((start, end));
        }
    }
    merged
}

/// Default in-memory reference index budget before spilling to external radix partitions (256 MiB).
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 256 * 1024 * 1024;

static DECONTAM_SPILL_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct TempDirGuard(std::path::PathBuf);

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self> {
        let seq = DECONTAM_SPILL_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "premixdb-{prefix}-{}-{seq}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_u32(w: &mut impl std::io::Write, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u64(w: &mut impl std::io::Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn read_opt_u32(r: &mut impl std::io::Read) -> Result<Option<u32>> {
    let mut b = [0u8; 4];
    match r.read_exact(&mut b) {
        Ok(()) => Ok(Some(u32::from_le_bytes(b))),
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(err) => Err(CoreError::Io(err)),
    }
}

fn read_u64(r: &mut impl std::io::Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_bytes(r: &mut impl std::io::Read, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

/// Decontaminate active documents against reference documents, optionally excising spans in place,
/// spilling via external radix partitioning when exceeding `DEFAULT_MEMORY_BUDGET_BYTES`.
pub fn decontaminate(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &mut [String],
    ref_docs: &[DocumentMeta],
    ref_texts: &[String],
    algorithm: DecontaminateAlgorithm,
    granularity: RemovalUnit,
) -> Result<DecontaminateResult> {
    decontaminate_with_budget(
        active,
        docs,
        texts,
        ref_docs,
        ref_texts,
        algorithm,
        granularity,
        DEFAULT_MEMORY_BUDGET_BYTES,
    )
}

/// Decontaminate active documents with an explicit memory budget for external radix spilling.
#[allow(clippy::too_many_arguments)]
pub fn decontaminate_with_budget(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &mut [String],
    ref_docs: &[DocumentMeta],
    ref_texts: &[String],
    algorithm: DecontaminateAlgorithm,
    granularity: RemovalUnit,
    memory_budget_bytes: usize,
) -> Result<DecontaminateResult> {
    if let DecontaminateAlgorithm::WordNgram(0) = algorithm {
        return Err(CoreError::InvalidArgument(
            "word n-gram decontamination requires n >= 1".to_string(),
        ));
    }

    let ref_total_bytes: usize = ref_texts.iter().map(String::len).sum();
    let multiplier = match algorithm {
        DecontaminateAlgorithm::WordNgram(n) => n.saturating_mul(2).max(2),
        _ => 2,
    };
    let estimated_ref_bytes = ref_total_bytes.saturating_mul(multiplier);
    let ordinals: Vec<u32> = active.iter().collect();

    let per_doc: Vec<(u32, Vec<ContaminationMatch>)> = if estimated_ref_bytes <= memory_budget_bytes
    {
        // Fast in-memory reference index keeping lexicographically smallest (ref_id, start, end).
        let mut ref_index: AHashMap<String, (String, usize, usize)> = AHashMap::new();
        for (doc, text) in ref_docs.iter().zip(ref_texts.iter()) {
            for (unit, start, end) in extract_units(text, algorithm) {
                let candidate = (doc.id.clone(), start, end);
                ref_index
                    .entry(unit)
                    .and_modify(|existing| {
                        if candidate < *existing {
                            *existing = candidate.clone();
                        }
                    })
                    .or_insert(candidate);
            }
        }

        ordinals
            .par_iter()
            .map(|&ord| {
                let text = &texts[ord as usize];
                let mut found = Vec::new();
                for (unit, start, end) in extract_units(text, algorithm) {
                    if let Some((ref_id, ref_start, ref_end)) = ref_index.get(&unit) {
                        found.push(ContaminationMatch {
                            start,
                            end,
                            reference: ref_id.clone(),
                            reference_start: *ref_start,
                            reference_end: *ref_end,
                        });
                    }
                }
                (ord, found)
            })
            .collect()
    } else {
        // External radix-partitioned join over reference and candidate units in bounded memory.
        use std::fs::File;
        use std::io::{BufReader, BufWriter, Write};

        let budget = memory_budget_bytes.max(1024);
        let num_parts = estimated_ref_bytes.div_ceil(budget).clamp(2, 64);
        let spill_dir = TempDirGuard::create("decontam-spill")?;
        let ref_paths: Vec<std::path::PathBuf> = (0..num_parts)
            .map(|p| spill_dir.0.join(format!("ref_{p:02}.bin")))
            .collect();
        let cand_paths: Vec<std::path::PathBuf> = (0..num_parts)
            .map(|p| spill_dir.0.join(format!("cand_{p:02}.bin")))
            .collect();

        {
            let mut ref_writers: Vec<BufWriter<File>> = ref_paths
                .iter()
                .map(|p| Ok(BufWriter::new(File::create(p)?)))
                .collect::<Result<Vec<_>>>()?;
            for (doc, text) in ref_docs.iter().zip(ref_texts.iter()) {
                for (unit, start, end) in extract_units(text, algorithm) {
                    let h = blake3::hash(unit.as_bytes());
                    let bucket = (h.as_bytes()[0] as usize) % num_parts;
                    let w = &mut ref_writers[bucket];
                    write_u32(w, unit.len() as u32)?;
                    w.write_all(unit.as_bytes())?;
                    write_u32(w, doc.id.len() as u32)?;
                    w.write_all(doc.id.as_bytes())?;
                    write_u64(w, start as u64)?;
                    write_u64(w, end as u64)?;
                }
            }
            for w in &mut ref_writers {
                w.flush()?;
            }
        }

        {
            let mut cand_writers: Vec<BufWriter<File>> = cand_paths
                .iter()
                .map(|p| Ok(BufWriter::new(File::create(p)?)))
                .collect::<Result<Vec<_>>>()?;
            for &ord in &ordinals {
                let text = &texts[ord as usize];
                for (unit, start, end) in extract_units(text, algorithm) {
                    let h = blake3::hash(unit.as_bytes());
                    let bucket = (h.as_bytes()[0] as usize) % num_parts;
                    let w = &mut cand_writers[bucket];
                    write_u32(w, unit.len() as u32)?;
                    w.write_all(unit.as_bytes())?;
                    write_u32(w, ord)?;
                    write_u64(w, start as u64)?;
                    write_u64(w, end as u64)?;
                }
            }
            for w in &mut cand_writers {
                w.flush()?;
            }
        }

        let mut matches_by_ord: AHashMap<u32, Vec<ContaminationMatch>> = AHashMap::new();
        for p in 0..num_parts {
            let mut ref_reader = BufReader::new(File::open(&ref_paths[p])?);
            let mut part_index: AHashMap<Vec<u8>, (String, usize, usize)> = AHashMap::new();
            while let Some(unit_len) = read_opt_u32(&mut ref_reader)? {
                let unit = read_bytes(&mut ref_reader, unit_len as usize)?;
                let id_len = read_opt_u32(&mut ref_reader)?.ok_or_else(|| {
                    CoreError::Integrity("truncated ref_id in decontam spill".into())
                })? as usize;
                let id_bytes = read_bytes(&mut ref_reader, id_len)?;
                let ref_id = String::from_utf8(id_bytes).map_err(|e| {
                    CoreError::Integrity(format!("invalid UTF-8 in decontam spill: {e}"))
                })?;
                let start = read_u64(&mut ref_reader)? as usize;
                let end = read_u64(&mut ref_reader)? as usize;
                let candidate = (ref_id, start, end);
                part_index
                    .entry(unit)
                    .and_modify(|existing| {
                        if candidate < *existing {
                            *existing = candidate.clone();
                        }
                    })
                    .or_insert(candidate);
            }
            if part_index.is_empty() {
                continue;
            }
            let mut cand_reader = BufReader::new(File::open(&cand_paths[p])?);
            while let Some(unit_len) = read_opt_u32(&mut cand_reader)? {
                let unit = read_bytes(&mut cand_reader, unit_len as usize)?;
                let ord = read_opt_u32(&mut cand_reader)?.ok_or_else(|| {
                    CoreError::Integrity("truncated ord in decontam spill".into())
                })?;
                let start = read_u64(&mut cand_reader)? as usize;
                let end = read_u64(&mut cand_reader)? as usize;
                if let Some((ref_id, ref_start, ref_end)) = part_index.get(&unit) {
                    matches_by_ord
                        .entry(ord)
                        .or_default()
                        .push(ContaminationMatch {
                            start,
                            end,
                            reference: ref_id.clone(),
                            reference_start: *ref_start,
                            reference_end: *ref_end,
                        });
                }
            }
        }

        ordinals
            .into_iter()
            .map(|ord| {
                let mut found = matches_by_ord.remove(&ord).unwrap_or_default();
                found.sort_by_key(|m| (m.start, m.end));
                (ord, found)
            })
            .collect()
    };

    let mut kept = RoaringBitmap::new();
    let mut matches = HashMap::new();
    let mut retained_ranges = HashMap::new();

    for (ord, found) in per_doc {
        let idx = ord as usize;
        if found.is_empty() {
            kept.insert(ord);
            continue;
        }
        let doc_id = docs[idx].id.clone();
        match granularity {
            RemovalUnit::Document => {
                matches.insert(doc_id, found);
            }
            RemovalUnit::Span => {
                let removed = coalesce_ranges(found.iter().map(|m| (m.start, m.end)).collect());
                let bytes = texts[idx].as_bytes();
                let mut cursor = 0usize;
                let mut kept_spans = Vec::new();
                let mut rebuilt = Vec::with_capacity(bytes.len());
                for (start, end) in removed {
                    if start > cursor {
                        kept_spans.push((cursor, start));
                        rebuilt.extend_from_slice(&bytes[cursor..start]);
                    }
                    cursor = cursor.max(end);
                }
                if cursor < bytes.len() {
                    kept_spans.push((cursor, bytes.len()));
                    rebuilt.extend_from_slice(&bytes[cursor..]);
                }
                texts[idx] = String::from_utf8(rebuilt).map_err(|err| {
                    CoreError::Integrity(format!("span excision produced invalid UTF-8: {err}"))
                })?;
                matches.insert(doc_id.clone(), found);
                retained_ranges.insert(doc_id, kept_spans);
                kept.insert(ord);
            }
        }
    }

    Ok(DecontaminateResult {
        kept,
        matches,
        retained_ranges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(id: &str) -> DocumentMeta {
        DocumentMeta {
            id: id.into(),
            corpus_id: "c".into(),
            source_key: id.into(),
            content_hash: "h".into(),
            byte_len: 0,
            char_len: 0,
        }
    }

    #[test]
    fn word_ngram_decontamination_drops_or_excises_overlapping_speech() {
        let overlap = "one two three four five six seven eight nine ten eleven twelve thirteen";
        let docs = vec![meta("clean"), meta("dirty")];
        let mut texts = vec![
            "completely independent training speech without overlap".into(),
            format!("prefix {overlap} suffix"),
        ];
        let ref_docs = vec![meta("bench")];
        let ref_texts = vec![format!("ref {overlap} tail")];
        let active: RoaringBitmap = (0..2).collect();

        let res = decontaminate(
            &active,
            &docs,
            &mut texts.clone(),
            &ref_docs,
            &ref_texts,
            DecontaminateAlgorithm::WordNgram(13),
            RemovalUnit::Document,
        )
        .unwrap();
        assert_eq!(res.kept.iter().collect::<Vec<_>>(), vec![0]);
        assert!(res.matches.contains_key("dirty"));

        let res_span = decontaminate(
            &active,
            &docs,
            &mut texts,
            &ref_docs,
            &ref_texts,
            DecontaminateAlgorithm::WordNgram(13),
            RemovalUnit::Span,
        )
        .unwrap();
        assert_eq!(res_span.kept.iter().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(texts[1], "prefix  suffix");
    }

    #[test]
    fn external_radix_spill_decontamination_matches_in_memory() {
        let overlap = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu";
        let docs = vec![meta("clean"), meta("dirty1"), meta("dirty2")];
        let orig_texts = vec![
            "unrelated prose about astronomy and telescopes".to_string(),
            format!("lead {overlap} trail"),
            format!("start {overlap} middle {overlap} end"),
        ];
        let ref_docs = vec![meta("bench_b"), meta("bench_a")];
        let ref_texts = vec![format!("x {overlap} y"), format!("z {overlap} w")];
        let active: RoaringBitmap = (0..3).collect();

        let mut mem_texts = orig_texts.clone();
        let mem = decontaminate_with_budget(
            &active,
            &docs,
            &mut mem_texts,
            &ref_docs,
            &ref_texts,
            DecontaminateAlgorithm::WordNgram(13),
            RemovalUnit::Span,
            usize::MAX,
        )
        .unwrap();

        let mut spill_texts = orig_texts;
        let spilled = decontaminate_with_budget(
            &active,
            &docs,
            &mut spill_texts,
            &ref_docs,
            &ref_texts,
            DecontaminateAlgorithm::WordNgram(13),
            RemovalUnit::Span,
            64,
        )
        .unwrap();

        assert_eq!(mem.kept, spilled.kept);
        assert_eq!(mem.matches, spilled.matches);
        assert_eq!(mem.retained_ranges, spilled.retained_ranges);
        assert_eq!(mem_texts, spill_texts);
    }
}
