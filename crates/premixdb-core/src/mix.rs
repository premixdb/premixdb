//! Deterministic splits, exact largest-remainder allocation, RegMix proposals, and document drawing.

use std::collections::{BTreeMap, BTreeSet};

use rand::SeedableRng;
use rand::seq::{IndexedRandom, SliceRandom};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma};

use crate::error::{CoreError, Result};
use crate::identity::{CanonicalHasher, from_hex};
use crate::ir::{BoundsSpec, RegMixSpec, SplitsSpec};

/// Split membership names in canonical order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SplitName {
    Train,
    Validation,
    Test,
}

impl SplitName {
    pub const ALL: [Self; 3] = [Self::Train, Self::Validation, Self::Test];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

/// Deterministic content-based split assignment bit-identical to `premixdb.schemas.splits.content_split`.
pub fn content_split(content_digest: &[u8; 32], policy: &SplitsSpec) -> SplitName {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"premixdb-content-split/v1\0");
    hasher.update(&policy.seed.to_be_bytes());
    hasher.update(content_digest);
    let digest = hasher.finalize();
    let value = u64::from_be_bytes(digest.as_bytes()[..8].try_into().unwrap());

    let scale = (1u128 << 64) as f64;
    let train_cutoff = (policy.train * scale) as u128;
    let val_cutoff = ((policy.train + policy.validation) * scale) as u128;
    let v = u128::from(value);
    if v < train_cutoff {
        SplitName::Train
    } else if v < val_cutoff {
        SplitName::Validation
    } else {
        SplitName::Test
    }
}

/// Exact largest-remainder allocation using `u128` scaled rational arithmetic.
/// Ties are broken deterministically by sorted domain label ascending; zero weights stay zero.
pub fn allocate_tokens(
    weights: &BTreeMap<String, f64>,
    budget: u64,
) -> Result<BTreeMap<String, u64>> {
    if weights.is_empty() {
        return Err(CoreError::InvalidArgument(
            "mixture weights cannot be empty".to_string(),
        ));
    }
    if budget == 0 {
        return Ok(weights.keys().map(|k| (k.clone(), 0)).collect());
    }

    // Scale finite non-negative weights to high-precision u128 integers (1e12 fixed scale)
    // so floor/remainder arithmetic is exact without floating drift.
    const SCALE: f64 = 1_000_000_000_000.0;
    let mut scaled: Vec<(&str, u128)> = Vec::with_capacity(weights.len());
    let mut total: u128 = 0;
    for (k, &w) in weights {
        if !w.is_finite() || w < 0.0 {
            return Err(CoreError::InvalidArgument(format!(
                "invalid weight {w} for domain {k:?}"
            )));
        }
        let s = (w * SCALE).round() as u128;
        scaled.push((k.as_str(), s));
        total = total.saturating_add(s);
    }
    if total == 0 {
        return Err(CoreError::InvalidArgument(
            "total weight must be positive".to_string(),
        ));
    }

    let b = u128::from(budget);
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut remainders: Vec<(&str, u128)> = Vec::with_capacity(scaled.len());
    let mut allocated: u64 = 0;

    for (k, s) in scaled {
        let num = s * b;
        let floor = (num / total) as u64;
        let rem = num % total;
        counts.insert(k.to_string(), floor);
        allocated += floor;
        if s > 0 {
            remainders.push((k, rem));
        }
    }

    // Sort by descending remainder, then ascending domain key.
    remainders.sort_by(|(ka, ra), (kb, rb)| rb.cmp(ra).then_with(|| ka.cmp(kb)));
    let leftover = (budget - allocated) as usize;
    for (k, _) in remainders.into_iter().take(leftover) {
        if let Some(slot) = counts.get_mut(k) {
            *slot += 1;
        }
    }

    Ok(counts)
}

/// Validate a weight vector against bounds and domain capacities.
pub fn validate_weights(
    weights: &BTreeMap<String, f64>,
    inventory: &BTreeMap<String, u64>,
    bounds: &BoundsSpec,
    tokens: u64,
    replacement: bool,
) -> Result<()> {
    if weights.len() != inventory.len() || weights.keys().any(|k| !inventory.contains_key(k)) {
        return Err(CoreError::InvalidArgument(
            "weights must name exactly the available strata".to_string(),
        ));
    }
    let mut sum = 0.0f64;
    for (k, &v) in weights {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(CoreError::InvalidArgument(format!(
                "weight for {k:?} must be finite in [0, 1]"
            )));
        }
        sum += v;
    }
    if (sum - 1.0).abs() > 1e-12 {
        return Err(CoreError::InvalidArgument(
            "mixture weights must sum to one".to_string(),
        ));
    }

    let (lower, upper) = resolved_bounds(inventory, bounds, tokens, replacement)?;
    for k in inventory.keys() {
        let w = weights[k];
        if w < lower[k] - 1e-12 || w > upper[k] + 1e-12 {
            return Err(CoreError::InvalidArgument(
                "candidate violates mixture bounds".to_string(),
            ));
        }
    }

    let epochs = if replacement {
        bounds.max_epochs.map(u64::from)
    } else {
        Some(1)
    };
    let mut budgets = vec![tokens];
    if let Some(ref_tokens) = bounds.reference_tokens
        && ref_tokens != tokens
    {
        budgets.push(ref_tokens);
    }
    for budget in budgets {
        let alloc = allocate_tokens(weights, budget)?;
        for (k, count) in alloc {
            let avail = inventory[&k];
            if count > 0 && (avail == 0 || epochs.is_some_and(|e| count > avail.saturating_mul(e)))
            {
                return Err(CoreError::InvalidArgument(format!(
                    "token allocation exceeds capacity for {k}"
                )));
            }
        }
    }
    Ok(())
}

fn resolved_bounds(
    inventory: &BTreeMap<String, u64>,
    bounds: &BoundsSpec,
    tokens: u64,
    replacement: bool,
) -> Result<(BTreeMap<String, f64>, BTreeMap<String, f64>)> {
    for k in bounds.lower.keys().chain(bounds.upper.keys()) {
        if !inventory.contains_key(k) {
            return Err(CoreError::InvalidArgument(format!(
                "bounds contain unknown stratum {k:?}"
            )));
        }
    }
    let epochs = if replacement {
        bounds.max_epochs.map(u64::from)
    } else {
        Some(1)
    };
    let budget = tokens.max(bounds.reference_tokens.unwrap_or(tokens));
    let mut lower = BTreeMap::new();
    let mut upper = BTreeMap::new();
    let mut lower_sum = 0.0f64;
    let mut upper_sum = 0.0f64;

    for (k, &avail) in inventory {
        let lo = bounds.lower.get(k).copied().unwrap_or(0.0);
        let hi_bound = bounds.upper.get(k).copied().unwrap_or(1.0);
        let hi = if avail == 0 {
            0.0
        } else if let Some(e) = epochs {
            if budget == 0 {
                hi_bound
            } else {
                hi_bound.min((avail.saturating_mul(e) as f64) / (budget as f64))
            }
        } else {
            hi_bound
        };
        if lo > hi + 1e-12 {
            return Err(CoreError::InvalidArgument(
                "mixture bounds and token capacities are infeasible".to_string(),
            ));
        }
        lower_sum += lo;
        upper_sum += hi;
        lower.insert(k.clone(), lo);
        upper.insert(k.clone(), hi);
    }

    if lower_sum > 1.0 + 1e-12 || upper_sum < 1.0 - 1e-12 {
        return Err(CoreError::InvalidArgument(
            "mixture bounds and token capacities are infeasible".to_string(),
        ));
    }
    Ok((lower, upper))
}

/// Generate `n_candidates` deterministic RegMix weight proposals using `ChaCha8Rng` + `Gamma`.
pub fn generate_regmix_candidates(
    spec: &RegMixSpec,
    inventory: &BTreeMap<String, u64>,
    bounds: &BoundsSpec,
    tokens: u64,
    n_candidates: usize,
    replacement: bool,
) -> Result<Vec<BTreeMap<String, f64>>> {
    spec.validate()?;
    if n_candidates == 0 || n_candidates > 10_000 {
        return Err(CoreError::InvalidArgument(
            "n_candidates must be between 1 and 10000".to_string(),
        ));
    }
    let population: u64 = inventory.values().sum();
    if inventory.is_empty() || population == 0 {
        return Err(CoreError::InvalidArgument(
            "mix requires a nonempty token population".to_string(),
        ));
    }
    let _ = resolved_bounds(inventory, bounds, tokens, replacement)?;

    let keys: Vec<String> = inventory.keys().cloned().collect();
    let active: Vec<&String> = keys.iter().filter(|k| inventory[*k] > 0).collect();

    if active.len() == 1 {
        let mut single = BTreeMap::new();
        for k in &keys {
            single.insert(k.clone(), if k == active[0] { 1.0 } else { 0.0 });
        }
        validate_weights(&single, inventory, bounds, tokens, replacement)?;
        return Ok(vec![single; n_candidates]);
    }

    let epochs = if replacement {
        bounds.max_epochs.map(u64::from)
    } else {
        Some(1)
    };
    let budget = tokens.max(bounds.reference_tokens.unwrap_or(tokens));
    if let Some(e) = epochs
        && budget == population.saturating_mul(e)
    {
        let natural: BTreeMap<String, f64> = inventory
            .iter()
            .map(|(k, &v)| (k.clone(), (v as f64) / (population as f64)))
            .collect();
        validate_weights(&natural, inventory, bounds, tokens, replacement)?;
        if n_candidates > 1 {
            return Err(CoreError::InvalidArgument(
                "only one feasible mixture: token budget exhausts all domain capacities"
                    .to_string(),
            ));
        }
        return Ok(vec![natural]);
    }

    // Log-space prior smoothing so large inventories never overflow.
    let max_log = active
        .iter()
        .map(|k| (inventory[*k] as f64).ln())
        .fold(f64::NEG_INFINITY, f64::max);
    let raw_prior: Vec<f64> = keys
        .iter()
        .map(|k| {
            let v = inventory[k];
            if v > 0 {
                (((v as f64).ln() - max_log) * spec.prior_power).exp()
            } else {
                0.0
            }
        })
        .collect();
    let prior_sum: f64 = raw_prior.iter().sum();
    let prior: Vec<f64> = raw_prior.into_iter().map(|v| v / prior_sum).collect();

    let steps = spec.concentration_steps as usize;
    let log_min = spec.min_concentration.ln();
    let log_max = spec.max_concentration.ln();
    let denom = (steps.saturating_sub(1)).max(1) as f64;
    let strengths: Vec<f64> = (0..steps)
        .map(|i| (log_min + (i as f64) * (log_max - log_min) / denom).exp())
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);
    let attempts = n_candidates
        .checked_mul(spec.oversample as usize)
        .ok_or_else(|| CoreError::InvalidArgument("oversample * n_candidates overflow".into()))?;

    let mut unique: BTreeSet<Vec<u64>> = BTreeSet::new();
    let mut unique_maps: Vec<BTreeMap<String, f64>> = Vec::new();

    for _ in 0..attempts {
        let &strength = strengths.choose(&mut rng).unwrap();
        let mut draw = Vec::with_capacity(keys.len());
        let mut sum = 0.0f64;
        for &p in &prior {
            let shape = p * strength;
            let sample = if shape > 0.0 {
                Gamma::new(shape, 1.0)
                    .map(|g| g.sample(&mut rng))
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            draw.push(sample);
            sum += sample;
        }
        if sum <= 0.0 || !sum.is_finite() {
            continue;
        }
        for v in &mut draw {
            *v /= sum;
        }
        if spec.minimum_weight > 0.0 {
            for v in &mut draw {
                if *v < spec.minimum_weight {
                    *v = 0.0;
                } else {
                    let units = *v / spec.minimum_weight;
                    if units.is_finite() {
                        *v = units.round() * spec.minimum_weight;
                    }
                }
            }
        }
        let renorm: f64 = draw.iter().sum();
        if renorm <= 0.0 || !renorm.is_finite() {
            continue;
        }
        let mut candidate = BTreeMap::new();
        let mut key_bits = Vec::with_capacity(keys.len());
        for (k, v) in keys.iter().zip(draw) {
            let norm = v / renorm;
            let bits = if norm == 0.0 {
                0.0f64.to_bits()
            } else {
                norm.to_bits()
            };
            key_bits.push(bits);
            candidate.insert(k.clone(), norm);
        }
        if validate_weights(&candidate, inventory, bounds, tokens, replacement).is_ok()
            && unique.insert(key_bits)
        {
            unique_maps.push(candidate);
        }
    }

    if unique_maps.len() < n_candidates {
        return Err(CoreError::InvalidArgument(format!(
            "only {} unique feasible mixtures found; increase oversample or loosen bounds",
            unique_maps.len()
        )));
    }

    // Sort deterministically by weight tuple then sample `n_candidates` reproducibly.
    unique_maps.sort_by(|a, b| {
        for k in &keys {
            let ord = a[k].total_cmp(&b[k]);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        std::cmp::Ordering::Equal
    });
    let mut indices: Vec<usize> = (0..unique_maps.len()).collect();
    indices.shuffle(&mut rng);
    let chosen = indices
        .into_iter()
        .take(n_candidates)
        .map(|i| unique_maps[i].clone())
        .collect();
    Ok(chosen)
}

/// Deterministically draw `(doc_index, token_len)` occurrences per domain to fulfill `allocations`.
pub fn draw_documents(
    domain_docs: &BTreeMap<String, Vec<usize>>,
    doc_ids: &[String],
    doc_lengths: &[usize],
    allocations: &BTreeMap<String, u64>,
    seed: u64,
) -> Result<Vec<(usize, usize)>> {
    let mut pieces: Vec<([u8; 32], usize, usize)> = Vec::new();
    for (label, &target) in allocations {
        let mut remaining = target as usize;
        if remaining == 0 {
            continue;
        }
        let docs = domain_docs.get(label).ok_or_else(|| {
            CoreError::InvalidArgument(format!("missing domain {label:?} in token pool"))
        })?;
        if docs.is_empty() {
            return Err(CoreError::InvalidArgument(format!(
                "domain {label:?} has zero non-empty documents"
            )));
        }
        let mut epoch = 0u64;
        while remaining > 0 {
            let mut order: Vec<([u8; 32], usize)> = docs
                .iter()
                .map(|&idx| {
                    (
                        draw_key("mixture-epoch", seed, label, epoch, &doc_ids[idx]),
                        idx,
                    )
                })
                .collect();
            order.sort_unstable();
            for (_, idx) in order {
                let take = remaining.min(doc_lengths[idx]);
                if take > 0 {
                    let sort_key = draw_key("mixture-order", seed, label, epoch, &doc_ids[idx]);
                    pieces.push((sort_key, idx, take));
                    remaining -= take;
                }
                if remaining == 0 {
                    break;
                }
            }
            epoch += 1;
        }
    }
    pieces.sort_unstable();
    Ok(pieces.into_iter().map(|(_, idx, len)| (idx, len)).collect())
}

fn draw_key(kind: &str, seed: u64, label: &str, epoch: u64, doc_id: &str) -> [u8; 32] {
    let mut h = CanonicalHasher::new(kind);
    h.u64(seed).str(label).u64(epoch);
    if let Ok(bytes) = from_hex(doc_id) {
        h.fixed(&bytes);
    } else {
        h.str(doc_id);
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::blake3_digest;

    #[test]
    fn exact_largest_remainder_allocation() {
        let mut weights = BTreeMap::new();
        weights.insert("a".into(), 0.5);
        weights.insert("b".into(), 0.5);
        let alloc = allocate_tokens(&weights, 3).unwrap();
        assert_eq!(alloc["a"], 2);
        assert_eq!(alloc["b"], 1);
    }

    #[test]
    fn regmix_is_deterministic_and_respects_bounds() {
        let mut inv = BTreeMap::new();
        inv.insert("science".into(), 1000);
        inv.insert("literature".into(), 1000);
        inv.insert("web".into(), 2000);
        let mut bounds = BoundsSpec::default();
        bounds.lower.insert("science".into(), 0.1);
        bounds.lower.insert("literature".into(), 0.1);
        bounds.lower.insert("web".into(), 0.1);

        let a = generate_regmix_candidates(&RegMixSpec::default(), &inv, &bounds, 512, 4, true)
            .unwrap();
        let b = generate_regmix_candidates(&RegMixSpec::default(), &inv, &bounds, 512, 4, true)
            .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 4);
        for w in &a {
            assert!((w.values().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(w["science"] >= 0.1 - 1e-12);
        }
    }

    #[test]
    fn content_split_matches_edge_policies() {
        let digest = blake3_digest(b"hello world");
        let all_train = SplitsSpec {
            train: 1.0,
            validation: 0.0,
            test: 0.0,
            seed: 0,
        };
        assert_eq!(content_split(&digest, &all_train), SplitName::Train);
    }
}
