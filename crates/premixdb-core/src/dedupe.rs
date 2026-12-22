//! Exact document/line deduplication, native MinHash/LSH, Jaccard, Cosine, and CSR greedy dedupe.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use ahash::{AHashMap, AHashSet};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::columns::ColumnData;
use crate::decontaminate::word_ngram_ranges;
use crate::error::{CoreError, Result};
use crate::identity::blake3_digest;
use crate::snapshot::DocumentMeta;

/// Default in-memory hash table budget before spilling to external radix partitions (256 MiB).
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 256 * 1024 * 1024;

static SPILL_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self> {
        let seq = SPILL_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "premixdb-{prefix}-{}-{seq}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Sort specification for choosing which duplicate document to retain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrderKey {
    pub field: String,
    pub descending: bool,
}

/// Output of a deduplication pass.
#[derive(Debug, Clone)]
pub struct DedupeResult {
    pub kept: RoaringBitmap,
    /// Map from dropped document ID -> retained winner document ID.
    pub dropped_to_kept: HashMap<String, String>,
}

/// MinHash + LSH configuration matching `DupekitIndex` defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinHashConfig {
    pub num_perms: usize,
    pub num_bands: usize,
    pub ngram_size: usize,
    pub seed: u64,
}

impl Default for MinHashConfig {
    fn default() -> Self {
        Self {
            num_perms: 128,
            num_bands: 16,
            ngram_size: 5,
            seed: 42,
        }
    }
}

impl MinHashConfig {
    pub fn validate(&self) -> Result<()> {
        if self.num_perms == 0 || self.num_bands == 0 || self.ngram_size == 0 {
            return Err(CoreError::InvalidArgument(
                "num_perms, num_bands, and ngram_size must be positive".to_string(),
            ));
        }
        if self.num_perms % self.num_bands != 0 {
            return Err(CoreError::InvalidArgument(
                "num_perms must be divisible by num_bands".to_string(),
            ));
        }
        Ok(())
    }
}

/// Per-document MinHash/LSH evidence record (replaces `marin-dupekit` + PyArrow).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinHashEvidence {
    pub exact_hash: [u8; 32],
    pub signature: Option<Vec<u64>>,
    pub lsh_buckets: Option<Vec<u64>>,
}

/// Sort active document ordinals according to `orders`, breaking final ties by document ID ascending.
pub fn order_ordinals<S: AsRef<str> + Sync>(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &[S],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Vec<u32> {
    let mut ordinals: Vec<u32> = active.iter().collect();
    ordinals.par_sort_unstable_by(|&a, &b| {
        compare_docs(a as usize, b as usize, docs, texts, orders, columns)
    });
    ordinals
}

fn compare_docs<S: AsRef<str>>(
    a: usize,
    b: usize,
    docs: &[DocumentMeta],
    texts: &[S],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Ordering {
    for key in orders {
        let ord = match key.field.as_str() {
            "text.bytes" | "bytes" => texts[a].as_ref().len().cmp(&texts[b].as_ref().len()),
            "text.characters" | "characters" => texts[a]
                .as_ref()
                .chars()
                .count()
                .cmp(&texts[b].as_ref().chars().count()),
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

/// Exact whole-document deduplication using parallel BLAKE3 hashing + verified UTF-8 text equality,
/// spilling via external radix partitioning when exceeding `DEFAULT_MEMORY_BUDGET_BYTES`.
pub fn exact_document_dedupe<S: AsRef<str> + Sync>(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &[S],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Result<DedupeResult> {
    exact_document_dedupe_with_budget(
        active,
        docs,
        texts,
        orders,
        columns,
        DEFAULT_MEMORY_BUDGET_BYTES,
    )
}

/// Exact whole-document deduplication with an explicit memory budget for external radix spilling.
pub fn exact_document_dedupe_with_budget<S: AsRef<str> + Sync>(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &[S],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
    memory_budget_bytes: usize,
) -> Result<DedupeResult> {
    let ordered = order_ordinals(active, docs, texts, orders, columns);
    let estimated_bytes = ordered.len().saturating_mul(64);

    if estimated_bytes <= memory_budget_bytes || ordered.len() <= 1 {
        let digests: Vec<[u8; 32]> = ordered
            .par_iter()
            .map(|&ord| blake3_digest(texts[ord as usize].as_ref().as_bytes()))
            .collect();

        let mut kept = RoaringBitmap::new();
        let mut dropped_to_kept = HashMap::new();
        let mut seen: AHashMap<[u8; 32], Vec<usize>> = AHashMap::with_capacity(ordered.len());

        for (&ord, digest) in ordered.iter().zip(digests) {
            let idx = ord as usize;
            let text = texts[idx].as_ref();
            let bucket = seen.entry(digest).or_default();
            if let Some(&winner_idx) = bucket.iter().find(|&&w| texts[w].as_ref() == text) {
                dropped_to_kept.insert(docs[idx].id.clone(), docs[winner_idx].id.clone());
            } else {
                bucket.push(idx);
                kept.insert(ord);
            }
        }

        return Ok(DedupeResult {
            kept,
            dropped_to_kept,
        });
    }

    // External radix partitioning: spill `(blake3_digest, ord)` records into P bucket files
    // in deterministic winner order, then deduplicate each bucket independently in bounded RAM.
    let budget = memory_budget_bytes.max(64);
    let num_parts = estimated_bytes.div_ceil(budget).clamp(2, 64);
    let spill_dir = TempDirGuard::create("dedupe-spill")?;
    let part_paths: Vec<PathBuf> = (0..num_parts)
        .map(|p| spill_dir.0.join(format!("part_{p:02}.bin")))
        .collect();

    {
        let mut writers: Vec<BufWriter<File>> = part_paths
            .iter()
            .map(|p| Ok(BufWriter::new(File::create(p)?)))
            .collect::<Result<Vec<_>>>()?;

        for chunk in ordered.chunks(4096) {
            let digests: Vec<[u8; 32]> = chunk
                .par_iter()
                .map(|&ord| blake3_digest(texts[ord as usize].as_ref().as_bytes()))
                .collect();
            for (&ord, digest) in chunk.iter().zip(digests) {
                let bucket = (digest[0] as usize) % num_parts;
                writers[bucket].write_all(&digest)?;
                writers[bucket].write_all(&ord.to_le_bytes())?;
            }
        }
        for w in &mut writers {
            w.flush()?;
        }
    }

    let mut kept = RoaringBitmap::new();
    let mut dropped_to_kept = HashMap::new();
    let mut record = [0u8; 36];

    for path in &part_paths {
        let mut reader = BufReader::new(File::open(path)?);
        let mut seen: AHashMap<[u8; 32], Vec<usize>> = AHashMap::new();
        loop {
            match reader.read_exact(&mut record) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(err) => return Err(CoreError::Io(err)),
            }
            let digest: [u8; 32] = record[..32].try_into().unwrap();
            let ord = u32::from_le_bytes(record[32..36].try_into().unwrap());
            let idx = ord as usize;
            let text = texts[idx].as_ref();
            let bucket = seen.entry(digest).or_default();
            if let Some(&winner_idx) = bucket.iter().find(|&&w| texts[w].as_ref() == text) {
                dropped_to_kept.insert(docs[idx].id.clone(), docs[winner_idx].id.clone());
            } else {
                bucket.push(idx);
                kept.insert(ord);
            }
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

// ---- Native Rust MinHash + LSH ----

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn generate_perm_coeffs(num_perms: usize, seed: u64) -> Vec<(u64, u64)> {
    let mut state = seed ^ 0xA076_1D64_78BD_642F;
    let mut coeffs = Vec::with_capacity(num_perms);
    for _ in 0..num_perms {
        let a = splitmix64(&mut state) | 1; // odd multiplier for bijection mod 2^64
        let b = splitmix64(&mut state);
        coeffs.push((a, b));
    }
    coeffs
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Compute BLAKE3 exact hash + MinHash signatures + LSH band buckets in parallel for every document.
/// Documents shorter than `config.ngram_size` Unicode scalar values receive no fuzzy evidence.
pub fn compute_minhash_lsh_evidence(
    texts: &[String],
    config: MinHashConfig,
) -> Result<Vec<MinHashEvidence>> {
    config.validate()?;
    let coeffs = generate_perm_coeffs(config.num_perms, config.seed);
    let rows_per_band = config.num_perms / config.num_bands;

    let results = texts
        .par_iter()
        .map(|text| {
            let exact_hash = blake3_digest(text.as_bytes());
            let char_offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
            if char_offsets.len() < config.ngram_size {
                return MinHashEvidence {
                    exact_hash,
                    signature: None,
                    lsh_buckets: None,
                };
            }

            let mut sig = vec![u64::MAX; config.num_perms];
            let n = config.ngram_size;
            let total_chars = char_offsets.len();
            for start_idx in 0..=(total_chars - n) {
                let byte_start = char_offsets[start_idx];
                let byte_end = if start_idx + n < total_chars {
                    char_offsets[start_idx + n]
                } else {
                    text.len()
                };
                let shingle_hash = fnv1a_64(&text.as_bytes()[byte_start..byte_end]);
                for (slot, &(a, b)) in sig.iter_mut().zip(coeffs.iter()) {
                    let h = a.wrapping_mul(shingle_hash).wrapping_add(b);
                    if h < *slot {
                        *slot = h;
                    }
                }
            }

            let mut buckets = Vec::with_capacity(config.num_bands);
            for (band_idx, band) in sig.chunks_exact(rows_per_band).enumerate() {
                let mut h = blake3::Hasher::new();
                h.update(&(band_idx as u64).to_le_bytes());
                for &v in band {
                    h.update(&v.to_le_bytes());
                }
                let digest = h.finalize();
                buckets.push(u64::from_le_bytes(
                    digest.as_bytes()[..8].try_into().unwrap(),
                ));
            }

            MinHashEvidence {
                exact_hash,
                signature: Some(sig),
                lsh_buckets: Some(buckets),
            }
        })
        .collect();

    Ok(results)
}

/// Generate deduplicated sorted candidate pairs `(a, b)` with `a < b` sharing at least one LSH band bucket.
pub fn minhash_lsh_candidates(texts: &[String], config: MinHashConfig) -> Result<Vec<(u32, u32)>> {
    let evidence = compute_minhash_lsh_evidence(texts, config)?;
    let mut postings: AHashMap<(usize, u64), Vec<u32>> = AHashMap::new();
    for (doc_idx, item) in evidence.iter().enumerate() {
        if let Some(buckets) = &item.lsh_buckets {
            for (band, &bucket) in buckets.iter().enumerate() {
                postings
                    .entry((band, bucket))
                    .or_default()
                    .push(doc_idx as u32);
            }
        }
    }

    let mut pairs: AHashSet<(u32, u32)> = AHashSet::new();
    for group in postings.values() {
        if group.len() < 2 {
            continue;
        }
        for i in 0..group.len() {
            for j in (i + 1)..group.len() {
                let a = group[i].min(group[j]);
                let b = group[i].max(group[j]);
                pairs.insert((a, b));
            }
        }
    }
    let mut out: Vec<(u32, u32)> = pairs.into_iter().collect();
    out.sort_unstable();
    Ok(out)
}

// ---- Verified Word N-Gram Jaccard Similarity ----

/// Compute verified word n-gram Jaccard edges `(a, b)` (`a < b`) with `jaccard >= threshold`.
/// When `candidates` is `None`, discovers candidate pairs via an inverted shingle posting map.
pub fn jaccard_edges(
    texts: &[String],
    n: usize,
    threshold: f64,
    candidates: Option<&[(u32, u32)]>,
) -> Result<Vec<(u32, u32)>> {
    if n == 0 {
        return Err(CoreError::InvalidArgument(
            "jaccard n-gram size must be positive".to_string(),
        ));
    }
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(CoreError::InvalidArgument(
            "jaccard threshold must be finite in [0, 1]".to_string(),
        ));
    }

    let shingle_sets: Vec<AHashSet<u64>> = texts
        .par_iter()
        .map(|text| {
            let mut set = AHashSet::new();
            for (unit, _, _) in word_ngram_ranges(text, n) {
                set.insert(fnv1a_64(unit.as_bytes()));
            }
            set
        })
        .collect();

    let cand_pairs: Vec<(u32, u32)> = if let Some(provided) = candidates {
        provided.to_vec()
    } else if threshold == 0.0 {
        let mut all = Vec::new();
        for i in 0..texts.len() {
            for j in (i + 1)..texts.len() {
                all.push((i as u32, j as u32));
            }
        }
        all
    } else {
        let mut postings: AHashMap<u64, Vec<u32>> = AHashMap::new();
        let mut empty_docs = Vec::new();
        for (idx, set) in shingle_sets.iter().enumerate() {
            if set.is_empty() {
                empty_docs.push(idx as u32);
            } else {
                for &h in set {
                    postings.entry(h).or_default().push(idx as u32);
                }
            }
        }
        let mut seen: AHashSet<(u32, u32)> = AHashSet::new();
        for group in postings.values() {
            if group.len() < 2 {
                continue;
            }
            for i in 0..group.len() {
                for j in (i + 1)..group.len() {
                    seen.insert((group[i], group[j]));
                }
            }
        }
        for i in 0..empty_docs.len() {
            for j in (i + 1)..empty_docs.len() {
                seen.insert((empty_docs[i], empty_docs[j]));
            }
        }
        let mut v: Vec<(u32, u32)> = seen.into_iter().collect();
        v.sort_unstable();
        v
    };

    let mut verified: Vec<(u32, u32)> = cand_pairs
        .par_iter()
        .filter_map(|&(a, b)| {
            let ai = a as usize;
            let bi = b as usize;
            if ai >= texts.len() || bi >= texts.len() || ai == bi {
                return None;
            }
            let sa = &shingle_sets[ai];
            let sb = &shingle_sets[bi];
            let score = if sa.is_empty() && sb.is_empty() {
                if texts[ai] == texts[bi] { 1.0 } else { 0.0 }
            } else {
                let (small, big) = if sa.len() <= sb.len() {
                    (sa, sb)
                } else {
                    (sb, sa)
                };
                let inter = small.iter().filter(|h| big.contains(*h)).count();
                let union = sa.len() + sb.len() - inter;
                if union == 0 {
                    0.0
                } else {
                    inter as f64 / union as f64
                }
            };
            if score >= threshold {
                Some((a.min(b), a.max(b)))
            } else {
                None
            }
        })
        .collect();

    verified.sort_unstable();
    verified.dedup();
    Ok(verified)
}

// ---- Verified Cosine Similarity ----

/// Compute verified cosine similarity edges `(a, b)` (`a < b`) with `cosine >= threshold`.
pub fn cosine_edges(vectors: &[Option<Vec<f64>>], threshold: f64) -> Result<Vec<(u32, u32)>> {
    if !threshold.is_finite() || !(-1.0..=1.0).contains(&threshold) {
        return Err(CoreError::InvalidArgument(
            "cosine threshold must be finite in [-1, 1]".to_string(),
        ));
    }

    let mut width: Option<usize> = None;
    let mut normalized: Vec<(u32, Vec<f64>)> = Vec::new();
    for (idx, maybe_vec) in vectors.iter().enumerate() {
        let Some(vec) = maybe_vec else {
            continue;
        };
        let w = *width.get_or_insert(vec.len());
        if vec.len() != w || vec.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidArgument(
                "cosine vectors require a fixed finite width".to_string(),
            ));
        }
        let max_abs = vec.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        if max_abs == 0.0 {
            continue;
        }
        let scaled: Vec<f64> = vec.iter().map(|&v| v / max_abs).collect();
        let norm = scaled.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 || !norm.is_finite() {
            continue;
        }
        let unit: Vec<f64> = scaled.into_iter().map(|v| v / norm).collect();
        normalized.push((idx as u32, unit));
    }

    let mut edges: Vec<(u32, u32)> = (0..normalized.len())
        .into_par_iter()
        .flat_map(|i| {
            let (id_a, ref va) = normalized[i];
            let mut local = Vec::new();
            for (id_b, vb) in &normalized[(i + 1)..] {
                let dot: f64 = va.iter().zip(vb.iter()).map(|(&x, &y)| x * y).sum();
                if dot >= threshold {
                    local.push((id_a.min(*id_b), id_a.max(*id_b)));
                }
            }
            local
        })
        .collect();

    edges.sort_unstable();
    edges.dedup();
    Ok(edges)
}

// ---- CSR Adjacency List Greedy Deduplication ----

/// Run deterministic greedy independent-set deduplication over a CSR adjacency graph.
///
/// Walks `order` (document indices in preference order). For each document `u`, if any
/// neighbor `v` has already been kept, drops `u` and records the kept neighbor with lowest
/// rank as its deterministic winner; otherwise keeps `u`.
pub fn greedy_csr_dedupe(
    num_docs: usize,
    edges: &[(u32, u32)],
    order: &[u32],
) -> (Vec<u32>, HashMap<u32, u32>) {
    // Build CSR adjacency offsets and neighbor list in O(V + E).
    let mut degrees = vec![0usize; num_docs];
    for &(a, b) in edges {
        let ai = a as usize;
        let bi = b as usize;
        if ai < num_docs && bi < num_docs && ai != bi {
            degrees[ai] += 1;
            degrees[bi] += 1;
        }
    }
    let mut offsets = Vec::with_capacity(num_docs + 1);
    let mut total = 0usize;
    offsets.push(0);
    for &deg in &degrees {
        total += deg;
        offsets.push(total);
    }
    let mut neighbors = vec![0u32; total];
    let mut cursor = offsets[..num_docs].to_vec();
    for &(a, b) in edges {
        let ai = a as usize;
        let bi = b as usize;
        if ai < num_docs && bi < num_docs && ai != bi {
            neighbors[cursor[ai]] = b;
            cursor[ai] += 1;
            neighbors[cursor[bi]] = a;
            cursor[bi] += 1;
        }
    }

    let mut kept_rank: Vec<Option<u32>> = vec![None; num_docs];
    let mut kept = Vec::new();
    let mut dropped_to_kept: HashMap<u32, u32> = HashMap::new();

    for &u in order {
        let ui = u as usize;
        if ui >= num_docs {
            continue;
        }
        let mut best_winner: Option<(u32, u32)> = None; // (rank, neighbor_id)
        for &v in &neighbors[offsets[ui]..offsets[ui + 1]] {
            if let Some(rank) = kept_rank[v as usize]
                && best_winner.is_none_or(|(best_r, _)| rank < best_r)
            {
                best_winner = Some((rank, v));
            }
        }
        if let Some((_, winner)) = best_winner {
            dropped_to_kept.insert(u, winner);
        } else {
            let rank = kept.len() as u32;
            kept_rank[ui] = Some(rank);
            kept.push(u);
        }
    }

    (kept, dropped_to_kept)
}

/// Run fuzzy MinHash/LSH + verified Jaccard + CSR greedy deduplication over `active` documents.
pub fn minhash_lsh_dedupe(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &[String],
    config: MinHashConfig,
    threshold: f64,
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Result<DedupeResult> {
    let active_ordinals: Vec<u32> = active.iter().collect();
    let sub_texts: Vec<String> = active_ordinals
        .iter()
        .map(|&ord| texts[ord as usize].clone())
        .collect();
    let candidates = minhash_lsh_candidates(&sub_texts, config)?;
    let verified = jaccard_edges(&sub_texts, config.ngram_size, threshold, Some(&candidates))?;

    // Map preference order into dense 0..active_ordinals.len() indices.
    let mut orig_to_dense: AHashMap<u32, u32> = AHashMap::with_capacity(active_ordinals.len());
    for (dense, &orig) in active_ordinals.iter().enumerate() {
        orig_to_dense.insert(orig, dense as u32);
    }
    let ordered_orig = order_ordinals(active, docs, texts, orders, columns);
    let ordered_dense: Vec<u32> = ordered_orig
        .iter()
        .map(|orig| orig_to_dense[orig])
        .collect();

    let (kept_dense, dropped_dense) =
        greedy_csr_dedupe(active_ordinals.len(), &verified, &ordered_dense);

    let mut kept = RoaringBitmap::new();
    for d in kept_dense {
        kept.insert(active_ordinals[d as usize]);
    }
    let mut dropped_to_kept = HashMap::with_capacity(dropped_dense.len());
    for (dropped_d, winner_d) in dropped_dense {
        let orig_dropped = active_ordinals[dropped_d as usize] as usize;
        let orig_winner = active_ordinals[winner_d as usize] as usize;
        dropped_to_kept.insert(docs[orig_dropped].id.clone(), docs[orig_winner].id.clone());
    }

    Ok(DedupeResult {
        kept,
        dropped_to_kept,
    })
}

/// Run verified Jaccard or Cosine similarity deduplication with CSR greedy graph selection.
pub fn similarity_jaccard_dedupe(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &[String],
    n: usize,
    threshold: f64,
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Result<DedupeResult> {
    let active_ordinals: Vec<u32> = active.iter().collect();
    let sub_texts: Vec<String> = active_ordinals
        .iter()
        .map(|&ord| texts[ord as usize].clone())
        .collect();
    let verified = jaccard_edges(&sub_texts, n, threshold, None)?;
    run_dense_greedy(
        active,
        &active_ordinals,
        docs,
        texts,
        &verified,
        orders,
        columns,
    )
}

pub fn similarity_cosine_dedupe(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    texts: &[String],
    vectors: &[Option<Vec<f64>>],
    threshold: f64,
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Result<DedupeResult> {
    let active_ordinals: Vec<u32> = active.iter().collect();
    let sub_vecs: Vec<Option<Vec<f64>>> = active_ordinals
        .iter()
        .map(|&ord| vectors[ord as usize].clone())
        .collect();
    let verified = cosine_edges(&sub_vecs, threshold)?;
    run_dense_greedy(
        active,
        &active_ordinals,
        docs,
        texts,
        &verified,
        orders,
        columns,
    )
}

fn run_dense_greedy(
    active: &RoaringBitmap,
    active_ordinals: &[u32],
    docs: &[DocumentMeta],
    texts: &[String],
    edges: &[(u32, u32)],
    orders: &[OrderKey],
    columns: &HashMap<String, ColumnData>,
) -> Result<DedupeResult> {
    let mut orig_to_dense: AHashMap<u32, u32> = AHashMap::with_capacity(active_ordinals.len());
    for (dense, &orig) in active_ordinals.iter().enumerate() {
        orig_to_dense.insert(orig, dense as u32);
    }
    let ordered_orig = order_ordinals(active, docs, texts, orders, columns);
    let ordered_dense: Vec<u32> = ordered_orig
        .iter()
        .map(|orig| orig_to_dense[orig])
        .collect();
    let (kept_dense, dropped_dense) =
        greedy_csr_dedupe(active_ordinals.len(), edges, &ordered_dense);

    let mut kept = RoaringBitmap::new();
    for d in kept_dense {
        kept.insert(active_ordinals[d as usize]);
    }
    let mut dropped_to_kept = HashMap::with_capacity(dropped_dense.len());
    for (dropped_d, winner_d) in dropped_dense {
        let orig_dropped = active_ordinals[dropped_d as usize] as usize;
        let orig_winner = active_ordinals[winner_d as usize] as usize;
        dropped_to_kept.insert(docs[orig_dropped].id.clone(), docs[orig_winner].id.clone());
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

    #[test]
    fn exact_dedupe_external_radix_spill_matches_in_memory() {
        let mut docs = Vec::new();
        let mut texts = Vec::new();
        for i in 0..80usize {
            let group = i % 25;
            let (d, t) = doc(
                &format!("doc_{i:03}"),
                &format!("uri_{:03}", 100 - i),
                &format!("payload for group {group}"),
            );
            docs.push(d);
            texts.push(t);
        }
        let active: RoaringBitmap = (0..docs.len() as u32).collect();
        let orders = vec![OrderKey {
            field: "object.uri".into(),
            descending: false,
        }];
        let in_mem = exact_document_dedupe_with_budget(
            &active,
            &docs,
            &texts,
            &orders,
            &HashMap::new(),
            usize::MAX,
        )
        .unwrap();
        // Force external radix spilling with a tiny 256-byte budget.
        let spilled = exact_document_dedupe_with_budget(
            &active,
            &docs,
            &texts,
            &orders,
            &HashMap::new(),
            256,
        )
        .unwrap();
        assert_eq!(in_mem.kept, spilled.kept);
        assert_eq!(in_mem.dropped_to_kept, spilled.dropped_to_kept);
        assert_eq!(spilled.kept.len(), 25);
    }

    #[test]
    fn minhash_lsh_jaccard_cosine_and_csr_greedy_work() {
        let base =
            "The quick brown fox jumps over the lazy dog in a sunlit meadow near the quiet river.";
        let near =
            "The quick brown fox jumps over the lazy dog in a sunlit meadow near the quiet stream.";
        let diff =
            "Quantum mechanics describes probabilistic wave functions of subatomic particles.";
        let texts = vec![base.to_string(), near.to_string(), diff.to_string()];

        let cands = minhash_lsh_candidates(&texts, MinHashConfig::default()).unwrap();
        assert!(cands.contains(&(0, 1)));
        assert!(!cands.contains(&(0, 2)));

        let j_edges = jaccard_edges(&texts, 5, 0.5, Some(&cands)).unwrap();
        assert_eq!(j_edges, vec![(0, 1)]);

        let (kept, dropped) = greedy_csr_dedupe(3, &j_edges, &[0, 1, 2]);
        assert_eq!(kept, vec![0, 2]);
        assert_eq!(dropped.get(&1), Some(&0));

        let vecs = vec![
            Some(vec![1.0, 0.0, 0.0]),
            Some(vec![0.99, 0.1, 0.0]),
            Some(vec![0.0, 1.0, 0.0]),
        ];
        let c_edges = cosine_edges(&vecs, 0.95).unwrap();
        assert_eq!(c_edges, vec![(0, 1)]);
    }
}
