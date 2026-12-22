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

/// Decontaminate active documents against reference documents, optionally excising spans in place.
pub fn decontaminate(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &mut [String],
    ref_docs: &[DocumentMeta],
    ref_texts: &[String],
    algorithm: DecontaminateAlgorithm,
    granularity: RemovalUnit,
) -> Result<DecontaminateResult> {
    if let DecontaminateAlgorithm::WordNgram(0) = algorithm {
        return Err(CoreError::InvalidArgument(
            "word n-gram decontamination requires n >= 1".to_string(),
        ));
    }

    // Build deterministic reference index keeping lexicographically smallest (ref_id, start, end).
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

    let ordinals: Vec<u32> = active.iter().collect();
    let per_doc: Vec<(u32, Vec<ContaminationMatch>)> = ordinals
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
        .collect();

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
}
