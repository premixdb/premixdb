//! Native HuggingFace `tokenizers` crate + ByteTokenizer + streaming u32/u8 shard packer.

use std::collections::BTreeMap;

use ahash::AHashMap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer as HfTokenizer;

use crate::decontaminate::coalesce_ranges;
use crate::error::{CoreError, Result};
use crate::identity::{CanonicalHasher, blake3_hex, to_hex};
use crate::ir::PackingSpec;

const SPANS_MAGIC: &[u8; 8] = b"PMXSPN1\0";

/// Token IDs paired with their UTF-8 byte `(start, end)` offsets.
pub type EncodedWithOffsets = (Vec<u32>, Vec<(usize, usize)>);

/// Supported tokenizer implementations.
pub enum CoreTokenizer {
    Byte,
    HuggingFace {
        inner: Box<HfTokenizer>,
        raw_json: Vec<u8>,
        asset_digest: String,
        definition_digest: String,
    },
}

impl CoreTokenizer {
    pub fn byte() -> Self {
        Self::Byte
    }

    /// Load a HuggingFace JSON tokenizer directly in Rust, rejecting truncation/padding/dropout.
    pub fn from_hf_json_bytes(data: &[u8]) -> Result<Self> {
        let asset_digest = blake3_hex(data);
        let parsed: serde_json::Value = serde_json::from_slice(data)?;
        if parsed
            .get("truncation")
            .is_some_and(|v| !v.is_null() && *v != serde_json::Value::Bool(false))
            || parsed
                .get("padding")
                .is_some_and(|v| !v.is_null() && *v != serde_json::Value::Bool(false))
        {
            return Err(CoreError::InvalidArgument(
                "tokenizer truncation and padding must be disabled; use dataset packing"
                    .to_string(),
            ));
        }
        if let Some(model) = parsed.get("model")
            && model
                .get("dropout")
                .is_some_and(|v| !v.is_null() && v.as_f64().is_some_and(|d| d > 0.0))
        {
            return Err(CoreError::InvalidArgument(
                "tokenizer BPE dropout must be disabled for deterministic encoding".to_string(),
            ));
        }
        let inner = HfTokenizer::from_bytes(data)
            .map_err(|err| CoreError::Tokenizer(format!("invalid tokenizer JSON: {err}")))?;
        let mut h = CanonicalHasher::new("tokenizer/v1");
        h.str("huggingface-rust").str(&asset_digest);
        let definition_digest = to_hex(&h.finish());
        Ok(Self::HuggingFace {
            inner: Box::new(inner),
            raw_json: data.to_vec(),
            asset_digest,
            definition_digest,
        })
    }

    /// Return raw tokenizer JSON bytes for HuggingFace tokenizers, or `None` for `Byte`.
    pub fn raw_json_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Byte => None,
            Self::HuggingFace { raw_json, .. } => Some(raw_json.as_slice()),
        }
    }

    pub fn definition_digest(&self) -> String {
        match self {
            Self::Byte => {
                let mut h = CanonicalHasher::new("tokenizer/v1");
                h.str("text.utf8_bytes/u32/no-special-tokens/v1");
                to_hex(&h.finish())
            }
            Self::HuggingFace {
                definition_digest, ..
            } => definition_digest.clone(),
        }
    }

    /// Encode text into `u32` token IDs without adding special tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Byte => Ok(text.as_bytes().iter().map(|&b| u32::from(b)).collect()),
            Self::HuggingFace { inner, .. } => {
                let encoding = inner
                    .encode(text, false)
                    .map_err(|err| CoreError::Tokenizer(err.to_string()))?;
                Ok(encoding.get_ids().to_vec())
            }
        }
    }

    /// Encode text into `(token_ids, utf8_byte_offsets)` for lazy provenance inspection.
    /// Rust strings are already UTF-8, so offsets from `tokenizers` are native byte indices.
    pub fn encode_with_byte_offsets(&self, text: &str) -> Result<EncodedWithOffsets> {
        match self {
            Self::Byte => {
                let ids = text.as_bytes().iter().map(|&b| u32::from(b)).collect();
                let offsets = (0..text.len()).map(|i| (i, i + 1)).collect();
                Ok((ids, offsets))
            }
            Self::HuggingFace { inner, .. } => {
                let encoding = inner
                    .encode(text, false)
                    .map_err(|err| CoreError::Tokenizer(err.to_string()))?;
                Ok((encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()))
            }
        }
    }

    /// Look up a token ID by string (e.g. `<|endoftext|>` -> 50256 for GPT-2).
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Byte => None,
            Self::HuggingFace { inner, .. } => inner.token_to_id(token),
        }
    }

    /// Decode `u32` token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        match self {
            Self::Byte => {
                let bytes: Vec<u8> = ids
                    .iter()
                    .filter(|&&id| id < 256)
                    .map(|&id| id as u8)
                    .collect();
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
            Self::HuggingFace { inner, .. } => inner
                .decode(ids, false)
                .map_err(|err| CoreError::Tokenizer(err.to_string())),
        }
    }

    /// Encode a batch of texts in parallel using `rayon`.
    pub fn encode_batch_parallel(&self, texts: &[String]) -> Result<Vec<Vec<u32>>> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }
}

/// Compact document-span lineage entry per packed sequence (no per-token protobuf bloat).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequenceSpan {
    pub doc_ordinal: u32,
    pub doc_id: String,
    pub corpus_id: String,
    pub doc_token_start: u32,
    pub seq_pos: u32,
    pub len: u32,
}

/// Lazily reconstructed UTF-8 byte-range provenance for one token position in a packed sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenByteRange {
    pub position: usize,
    pub token_id: u32,
    pub document_id: Option<String>,
    pub start_byte: Option<usize>,
    pub end_byte: Option<usize>,
}

/// Encode per-sequence span lineage in compact binary `PMXSPN1` format with interned ID tables.
pub fn encode_spans_binary(spans: &[Vec<SequenceSpan>]) -> Vec<u8> {
    let mut doc_map: AHashMap<&str, u32> = AHashMap::new();
    let mut doc_ids: Vec<&str> = Vec::new();
    let mut corpus_map: AHashMap<&str, u32> = AHashMap::new();
    let mut corpus_ids: Vec<&str> = Vec::new();

    for seq in spans {
        for s in seq {
            if !doc_map.contains_key(s.doc_id.as_str()) {
                let id = doc_ids.len() as u32;
                doc_ids.push(s.doc_id.as_str());
                doc_map.insert(s.doc_id.as_str(), id);
            }
            if !corpus_map.contains_key(s.corpus_id.as_str()) {
                let id = corpus_ids.len() as u32;
                corpus_ids.push(s.corpus_id.as_str());
                corpus_map.insert(s.corpus_id.as_str(), id);
            }
        }
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(SPANS_MAGIC);
    buf.extend_from_slice(&(doc_ids.len() as u32).to_le_bytes());
    for s in &doc_ids {
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    buf.extend_from_slice(&(corpus_ids.len() as u32).to_le_bytes());
    for s in &corpus_ids {
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    buf.extend_from_slice(&(spans.len() as u32).to_le_bytes());
    for seq in spans {
        buf.extend_from_slice(&(seq.len() as u32).to_le_bytes());
        for s in seq {
            buf.extend_from_slice(&s.doc_ordinal.to_le_bytes());
            buf.extend_from_slice(&doc_map[s.doc_id.as_str()].to_le_bytes());
            buf.extend_from_slice(&corpus_map[s.corpus_id.as_str()].to_le_bytes());
            buf.extend_from_slice(&s.doc_token_start.to_le_bytes());
            buf.extend_from_slice(&s.seq_pos.to_le_bytes());
            buf.extend_from_slice(&s.len.to_le_bytes());
        }
    }
    buf
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > bytes.len() {
        return Err(CoreError::Integrity(
            "unexpected EOF in binary spans blob".into(),
        ));
    }
    let v = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn read_table(bytes: &[u8], pos: &mut usize) -> Result<Vec<String>> {
    let count = read_u32(bytes, pos)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = read_u32(bytes, pos)? as usize;
        if *pos + len > bytes.len() {
            return Err(CoreError::Integrity(
                "unexpected EOF reading string in binary spans blob".into(),
            ));
        }
        let s = std::str::from_utf8(&bytes[*pos..*pos + len])
            .map_err(|err| CoreError::Integrity(format!("invalid UTF-8 in spans blob: {err}")))?;
        *pos += len;
        out.push(s.to_string());
    }
    Ok(out)
}

/// Decode per-sequence span lineage from `PMXSPN1` binary format (with legacy JSON fallback).
pub fn decode_spans_binary(bytes: &[u8]) -> Result<Vec<Vec<SequenceSpan>>> {
    if bytes.len() < SPANS_MAGIC.len() || &bytes[..SPANS_MAGIC.len()] != SPANS_MAGIC {
        return Ok(serde_json::from_slice(bytes)?);
    }
    let mut pos = SPANS_MAGIC.len();
    let doc_ids = read_table(bytes, &mut pos)?;
    let corpus_ids = read_table(bytes, &mut pos)?;
    let num_seqs = read_u32(bytes, &mut pos)? as usize;
    let mut out = Vec::with_capacity(num_seqs);
    for _ in 0..num_seqs {
        let count = read_u32(bytes, &mut pos)? as usize;
        let mut seq = Vec::with_capacity(count);
        for _ in 0..count {
            let doc_ordinal = read_u32(bytes, &mut pos)?;
            let doc_idx = read_u32(bytes, &mut pos)? as usize;
            let corpus_idx = read_u32(bytes, &mut pos)? as usize;
            let doc_token_start = read_u32(bytes, &mut pos)?;
            let seq_pos = read_u32(bytes, &mut pos)?;
            let len = read_u32(bytes, &mut pos)?;
            let doc_id = doc_ids
                .get(doc_idx)
                .ok_or_else(|| CoreError::Integrity("span doc_id index out of bounds".into()))?
                .clone();
            let corpus_id = corpus_ids
                .get(corpus_idx)
                .ok_or_else(|| CoreError::Integrity("span corpus_id index out of bounds".into()))?
                .clone();
            seq.push(SequenceSpan {
                doc_ordinal,
                doc_id,
                corpus_id,
                doc_token_start,
                seq_pos,
                len,
            });
        }
        out.push(seq);
    }
    if pos != bytes.len() {
        return Err(CoreError::Integrity(
            "trailing bytes in binary spans blob".into(),
        ));
    }
    Ok(out)
}

/// Packing profile statistics matching PremixDB's `DatasetProfile`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackingProfile {
    pub source_documents: u64,
    pub source_content_bytes: u64,
    pub source_characters: u64,
    pub document_occurrences: u64,
    pub planned_content_tokens: u64,
    pub content_tokens: u64,
    pub separator_tokens: u64,
    pub dropped_tokens: u64,
    pub padding_tokens: u64,
    pub sequences: u64,
    pub output_tokens: u64,
    pub source_tokens: BTreeMap<String, u64>,
    pub stratum_tokens: BTreeMap<String, u64>,
    pub planned_stratum_tokens: BTreeMap<String, u64>,
    pub documents_per_sequence: BTreeMap<u64, u64>,
    pub boundary_crossing_sequences: u64,
}

/// Materialized packed shard buffers ready for content-addressed persistence.
#[derive(Debug, Clone)]
pub struct PackedShards {
    /// Little-endian `u32` token stream (`sequences * sequence_length * 4` bytes).
    pub tokens_le: Vec<u8>,
    /// `u8` attention mask (`1` for content+separator, `0` for padding).
    pub attention_mask: Vec<u8>,
    /// `u8` loss mask (`1` for content+separator, `0` for padding).
    pub loss_mask: Vec<u8>,
    /// Per-sequence compact document-span lineage.
    pub spans: Vec<Vec<SequenceSpan>>,
    /// Exact packing profile & geometry.
    pub profile: PackingProfile,
}

/// Input document occurrence for streaming concatenation packing.
pub struct PackOccurrence<'a> {
    pub doc_ordinal: u32,
    pub doc_id: &'a str,
    pub corpus_id: &'a str,
    pub stratum: Option<&'a str>,
    pub byte_len: u64,
    pub char_len: u64,
    pub tokens: &'a [u32],
}

/// Pack document occurrences into fixed-length little-endian `u32` token and `u8` mask shards.
pub fn pack_occurrences(
    occurrences: &[PackOccurrence<'_>],
    packing: PackingSpec,
    planned_stratum_tokens: BTreeMap<String, u64>,
) -> Result<PackedShards> {
    packing.validate()?;
    let seq_len = packing.sequence_length;

    let mut unique_docs: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    let mut planned_content = 0u64;
    let mut total_separators = 0u64;
    for occ in occurrences {
        unique_docs
            .entry(occ.doc_id)
            .or_insert((occ.byte_len, occ.char_len));
        planned_content += occ.tokens.len() as u64;
        if packing.separator.is_some() {
            total_separators += 1;
        }
    }
    let total_stream = planned_content + total_separators;
    let num_sequences = if packing.pad_token.is_none() {
        total_stream / seq_len as u64
    } else if total_stream == 0 {
        0
    } else {
        total_stream.div_ceil(seq_len as u64)
    };
    let output_tokens = num_sequences * seq_len as u64;

    let mut tokens_le = Vec::with_capacity((output_tokens as usize) * 4);
    let mut attention_mask = Vec::with_capacity(output_tokens as usize);
    let mut loss_mask = Vec::with_capacity(output_tokens as usize);
    let mut spans: Vec<Vec<SequenceSpan>> = vec![Vec::new(); num_sequences as usize];

    let mut source_tokens: BTreeMap<String, u64> = BTreeMap::new();
    let mut stratum_tokens: BTreeMap<String, u64> = BTreeMap::new();
    for key in planned_stratum_tokens.keys() {
        stratum_tokens.insert(key.clone(), 0);
    }

    let mut doc_seq_intervals: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    let mut emitted_content = 0u64;
    let mut emitted_separators = 0u64;
    let mut cursor = 0usize;
    let limit = output_tokens as usize;

    for occ in occurrences {
        if cursor >= limit {
            break;
        }
        let occ_start = cursor;
        let mut doc_tok_pos = 0usize;
        let max_take = occ.tokens.len().min(limit - cursor);
        while doc_tok_pos < max_take {
            let seq_idx = cursor / seq_len;
            let seq_pos = cursor % seq_len;
            let chunk = (max_take - doc_tok_pos).min(seq_len - seq_pos);
            for &tok in &occ.tokens[doc_tok_pos..doc_tok_pos + chunk] {
                tokens_le.extend_from_slice(&tok.to_le_bytes());
                attention_mask.push(1);
                loss_mask.push(1);
            }
            spans[seq_idx].push(SequenceSpan {
                doc_ordinal: occ.doc_ordinal,
                doc_id: occ.doc_id.to_string(),
                corpus_id: occ.corpus_id.to_string(),
                doc_token_start: doc_tok_pos as u32,
                seq_pos: seq_pos as u32,
                len: chunk as u32,
            });
            cursor += chunk;
            doc_tok_pos += chunk;
        }
        emitted_content += max_take as u64;
        *source_tokens.entry(occ.corpus_id.to_string()).or_insert(0) += max_take as u64;
        if let Some(stratum) = occ.stratum {
            *stratum_tokens.entry(stratum.to_string()).or_insert(0) += max_take as u64;
        }

        if let Some(sep) = packing.separator
            && cursor < limit
        {
            tokens_le.extend_from_slice(&sep.to_le_bytes());
            attention_mask.push(1);
            loss_mask.push(1);
            cursor += 1;
            emitted_separators += 1;
        }

        if cursor > occ_start {
            let first_seq = occ_start / seq_len;
            let last_seq_excl = (cursor - 1) / seq_len + 1;
            doc_seq_intervals
                .entry(occ.doc_id)
                .or_default()
                .push((first_seq, last_seq_excl));
        }
    }

    let padding_tokens = (limit - cursor) as u64;
    if let Some(pad) = packing.pad_token {
        for _ in cursor..limit {
            tokens_le.extend_from_slice(&pad.to_le_bytes());
            attention_mask.push(0);
            loss_mask.push(0);
        }
    }

    // Compute exact documents_per_sequence histogram via sweep-line over coalesced intervals.
    let mut events: BTreeMap<usize, i64> = BTreeMap::new();
    events.insert(0, 0);
    events.insert(num_sequences as usize, 0);
    for intervals in doc_seq_intervals.values() {
        for (s, e) in coalesce_ranges(intervals.clone()) {
            *events.entry(s).or_insert(0) += 1;
            *events.entry(e).or_insert(0) -= 1;
        }
    }
    let mut histogram: BTreeMap<u64, u64> = BTreeMap::new();
    let mut prev = 0usize;
    let mut active = 0i64;
    for (pos, delta) in events {
        if pos > prev {
            *histogram.entry(active as u64).or_insert(0) += (pos - prev) as u64;
        }
        active += delta;
        prev = pos;
    }
    let boundary_crossing_sequences: u64 = histogram
        .iter()
        .filter(|&(&docs, _)| docs > 1)
        .map(|(_, &cnt)| cnt)
        .sum();

    let source_content_bytes: u64 = unique_docs.values().map(|&(b, _)| b).sum();
    let source_characters: u64 = unique_docs.values().map(|&(_, c)| c).sum();
    let dropped_tokens =
        (planned_content - emitted_content) + (total_separators - emitted_separators);

    let profile = PackingProfile {
        source_documents: unique_docs.len() as u64,
        source_content_bytes,
        source_characters,
        document_occurrences: occurrences.len() as u64,
        planned_content_tokens: planned_content,
        content_tokens: emitted_content,
        separator_tokens: emitted_separators,
        dropped_tokens,
        padding_tokens,
        sequences: num_sequences,
        output_tokens,
        source_tokens,
        stratum_tokens,
        planned_stratum_tokens,
        documents_per_sequence: histogram,
        boundary_crossing_sequences,
    };

    Ok(PackedShards {
        tokens_le,
        attention_mask,
        loss_mask,
        spans,
        profile,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_and_packing_matches_expected_layout() {
        let tok = CoreTokenizer::byte();
        let ids = tok.encode("hello").unwrap();
        assert_eq!(ids, vec![104, 101, 108, 108, 111]);

        let occ = vec![PackOccurrence {
            doc_ordinal: 0,
            doc_id: "doc0",
            corpus_id: "c0",
            stratum: Some("s0"),
            byte_len: 5,
            char_len: 5,
            tokens: &ids,
        }];
        let packed = pack_occurrences(
            &occ,
            PackingSpec {
                sequence_length: 8,
                separator: Some(256),
                pad_token: Some(257),
            },
            BTreeMap::from([("s0".into(), 5)]),
        )
        .unwrap();

        let decoded_ids: Vec<u32> = packed
            .tokens_le
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(decoded_ids, vec![104, 101, 108, 108, 111, 256, 257, 257]);
        assert_eq!(packed.attention_mask, vec![1, 1, 1, 1, 1, 1, 0, 0]);
        assert_eq!(packed.loss_mask, vec![1, 1, 1, 1, 1, 1, 0, 0]);
        assert_eq!(packed.profile.sequences, 1);
        assert_eq!(packed.profile.content_tokens, 5);
        assert_eq!(packed.profile.separator_tokens, 1);
        assert_eq!(packed.profile.padding_tokens, 2);
    }

    #[test]
    fn gpt2_tokenizer_loads_and_encodes_natively_in_rust() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/premixdb/data/gpt2-tokenizer.json");
        let bytes = std::fs::read(&path).unwrap();
        let tok = CoreTokenizer::from_hf_json_bytes(&bytes).unwrap();
        assert_eq!(tok.token_to_id("<|endoftext|>"), Some(50256));
        assert_eq!(tok.encode("hello").unwrap(), vec![31373]);
    }
}
