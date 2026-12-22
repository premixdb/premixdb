//! Exact document and line deduplication with deterministic `order_by` tie-breaking.

use std::cmp::Ordering;
use std::collections::HashMap;

use ahash::AHashMap;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::columns::ColumnData;
use crate::error::Result;
use crate::identity::blake3_digest;
use crate::snapshot::DocumentMeta;

/// Sort specification for choosing which duplicate document to retain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrderKey {
    pub field: String,
    pub descending: bool,
}

/// Output of an exact deduplication pass.
#[derive(Debug, Clone)]
pub struct DedupeResult {
    pub kept: RoaringBitmap,
    /// Map from dropped document ID -> retained winner document ID.
    pub dropped_to_kept: HashMap<String, String>,
}

/// Sort active document ordinals according to `orders`, breaking final ties by document ID ascending.
pub fn order_ordinals(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &[String],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Vec<u32> {
    let mut ordinals: Vec<u32> = active.iter().collect();
    ordinals.sort_by(|&a, &b| compare_docs(a as usize, b as usize, docs, texts, orders, columns));
    ordinals
}

fn compare_docs(
    a: usize,
    b: usize,
    docs: &[DocumentMeta],
    texts: &[String],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Ordering {
    for key in orders {
        let ord = match key.field.as_str() {
            "text.bytes" | "bytes" => texts[a].len().cmp(&texts[b].len()),
            "text.characters" | "characters" => {
                texts[a].chars().count().cmp(&texts[b].chars().count())
            }
            "object.uri" | "source_key" => docs[a].source_key.cmp(&docs[b].source_key),
            other => match columns.get(other) {
                Some(ColumnData::Int64(vals)) => cmp_opt_ord(vals[a], vals[b]),
                Some(ColumnData::Uint64(vals)) => cmp_opt_ord(vals[a], vals[b]),
                Some(ColumnData::Float64(vals)) => cmp_opt_f64(vals[a], vals[b]),
                Some(ColumnData::Text(vals)) => cmp_opt_ord(vals[a].as_deref(), vals[b].as_deref()),
                _ => Ordering::Equal,
            },
        };
        if ord != Ordering::Equal {
            return if key.descending { ord.reverse() } else { ord };
        }
    }
    docs[a].id.cmp(&docs[b].id)
}

fn cmp_opt_ord<T: Ord>(a: Option<T>, b: Option<T>) -> Ordering {
    match (a, b) {
        (Some(av), Some(bv)) => av.cmp(&bv),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_opt_f64(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(av), Some(bv)) => av.total_cmp(&bv),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

/// Exact whole-document deduplication using BLAKE3 hashing + verified UTF-8 text equality.
pub fn exact_document_dedupe(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &[String],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Result<DedupeResult> {
    let ordered = order_ordinals(active, docs, texts, orders, columns);
    let mut kept = RoaringBitmap::new();
    let mut dropped_to_kept = HashMap::new();

    // Map BLAKE3 digest -> list of kept ordinals sharing that digest (handles theoretical collisions).
    let mut seen: AHashMap<[u8; 32], Vec<usize>> = AHashMap::with_capacity(ordered.len());

    for ord in ordered {
        let idx = ord as usize;
        let digest = blake3_digest(texts[idx].as_bytes());
        let bucket = seen.entry(digest).or_default();
        if let Some(&winner_idx) = bucket.iter().find(|&&w| texts[w] == texts[idx]) {
            dropped_to_kept.insert(docs[idx].id.clone(), docs[winner_idx].id.clone());
        } else {
            bucket.push(idx);
            kept.insert(ord);
        }
    }

    Ok(DedupeResult {
        kept,
        dropped_to_kept,
    })
}

/// Exact line deduplication (Document mode drops docs with any duplicate non-empty line;
/// Span mode excises duplicate lines in-place, returning updated texts).
pub fn exact_line_dedupe(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &mut [String],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
    span_mode: bool,
) -> Result<DedupeResult> {
    let ordered = order_ordinals(active, docs, texts, orders, columns);
    let mut kept = RoaringBitmap::new();
    let mut dropped_to_kept = HashMap::new();
    let mut seen_lines: AHashMap<String, usize> = AHashMap::new();

    for ord in ordered {
        let idx = ord as usize;
        let text = texts[idx].clone();
        if !span_mode {
            let mut winner: Option<usize> = None;
            for line in text.split('\n') {
                if !line.is_empty()
                    && let Some(&w) = seen_lines.get(line)
                {
                    winner = Some(w);
                    break;
                }
            }
            if let Some(w) = winner {
                dropped_to_kept.insert(docs[idx].id.clone(), docs[w].id.clone());
            } else {
                for line in text.split('\n') {
                    if !line.is_empty() {
                        seen_lines.entry(line.to_string()).or_insert(idx);
                    }
                }
                kept.insert(ord);
            }
        } else {
            let mut retained = Vec::new();
            for line in text.split('\n') {
                if line.is_empty() {
                    retained.push(line);
                } else if !seen_lines.contains_key(line) {
                    seen_lines.insert(line.to_string(), idx);
                    retained.push(line);
                }
            }
            texts[idx] = retained.join("\n");
            kept.insert(ord);
        }
    }

    Ok(DedupeResult {
        kept,
        dropped_to_kept,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, key: &str, text: &str) -> (DocumentMeta, String) {
        (
            DocumentMeta {
                id: id.into(),
                corpus_id: "c0".into(),
                source_key: key.into(),
                content_hash: "h".into(),
                byte_len: text.len() as u64,
                char_len: text.chars().count() as u64,
            },
            text.to_string(),
        )
    }

    #[test]
    fn exact_dedupe_respects_order_by_and_records_winner() {
        let (d0, t0) = doc("id_z", "uri_b", "same text");
        let (d1, t1) = doc("id_a", "uri_a", "same text");
        let (d2, t2) = doc("id_m", "uri_c", "unique text");
        let docs = vec![d0, d1, d2];
        let texts = vec![t0, t1, t2];
        let active: RoaringBitmap = (0..3).collect();

        let orders = vec![OrderKey {
            field: "object.uri".into(),
            descending: false,
        }];
        let res = exact_document_dedupe(&active, &docs, &texts, &orders, &HashMap::new()).unwrap();
        assert_eq!(res.kept.iter().collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(
            res.dropped_to_kept.get("id_z").map(String::as_str),
            Some("id_a")
        );
    }
}
