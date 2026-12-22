use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::columns::FieldProjection;
use crate::decontaminate::DecontaminateSpec;
use crate::dedupe::OrderKey;
use crate::error::{CoreError, Result};
use crate::identity::{CanonicalHasher, Digest};

/// Comparison operator for scalar field predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ComparisonOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl ComparisonOp {
    fn tag(self) -> u8 {
        match self {
            Self::Eq => 1,
            Self::Ne => 2,
            Self::Lt => 3,
            Self::Le => 4,
            Self::Gt => 5,
            Self::Ge => 6,
        }
    }
}

/// Typed scalar value used in filter predicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ScalarValue {
    Int(i64),
    Uint(u64),
    Float(f64),
    Text(String),
    Bool(bool),
}

impl ScalarValue {
    pub fn validate(&self) -> Result<()> {
        if let Self::Float(v) = self
            && !v.is_finite()
        {
            return Err(CoreError::InvalidArgument(
                "comparison value must be finite".to_string(),
            ));
        }
        Ok(())
    }

    pub fn hash_into(&self, hasher: &mut CanonicalHasher) {
        match self {
            Self::Int(v) => {
                hasher.fixed(&[1]).i64(*v);
            }
            Self::Uint(v) => {
                hasher.fixed(&[2]).u64(*v);
            }
            Self::Float(v) => {
                hasher.fixed(&[3]).f64(*v);
            }
            Self::Text(v) => {
                hasher.fixed(&[4]).str(v);
            }
            Self::Bool(v) => {
                hasher.fixed(&[5]).bool(*v);
            }
        }
    }
}

/// Single scalar filter predicate (`p.where(field <op> value)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilterExpr {
    pub field: String,
    pub op: ComparisonOp,
    pub value: ScalarValue,
}

impl FilterExpr {
    pub fn validate(&self) -> Result<()> {
        if self.field.trim().is_empty() {
            return Err(CoreError::InvalidArgument(
                "filter field name must not be empty".to_string(),
            ));
        }
        self.value.validate()
    }

    pub fn digest(&self) -> Digest {
        let mut h = CanonicalHasher::new("filter-expr/v1");
        h.str(&self.field).fixed(&[self.op.tag()]);
        self.value.hash_into(&mut h);
        h.finish()
    }
}

/// Single step in a declarative query plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum QueryStep {
    Filter {
        expr: FilterExpr,
        #[serde(default)]
        projection: FieldProjection,
    },
    DocumentIds {
        ids: Vec<String>,
    },
    ExactDedupe {
        #[serde(default)]
        order_by: Vec<OrderKey>,
        #[serde(default)]
        line_level: bool,
        #[serde(default)]
        span_mode: bool,
    },
    IndexedDedupe {
        index_name: String,
        #[serde(default)]
        threshold: Option<f64>,
        #[serde(default)]
        order_by: Vec<OrderKey>,
    },
    SimilarityDedupe {
        algorithm: String,
        threshold: f64,
        #[serde(default)]
        n: usize,
        #[serde(default)]
        embedding_field: Option<String>,
        #[serde(default)]
        order_by: Vec<OrderKey>,
    },
}

/// Complete declarative query plan over one or more snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryPlan {
    pub snapshot_ids: Vec<String>,
    #[serde(default)]
    pub steps: Vec<QueryStep>,
    #[serde(default)]
    pub decontaminate: Option<DecontaminateSpec>,
}

impl QueryPlan {
    pub fn digest(&self) -> Result<Digest> {
        let json = serde_json::to_vec(self)?;
        let mut h = CanonicalHasher::new("query-plan/v1");
        h.bytes(&json);
        Ok(h.finish())
    }
}

/// Train/validation/test split fractions (`p.Splits(...)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SplitsSpec {
    pub train: f64,
    pub validation: f64,
    pub test: f64,
    #[serde(default)]
    pub seed: u64,
}

impl Default for SplitsSpec {
    fn default() -> Self {
        Self {
            train: 0.8,
            validation: 0.1,
            test: 0.1,
            seed: 0,
        }
    }
}

impl SplitsSpec {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(CoreError::InvalidArgument(format!(
                    "{name} split must be finite and in [0, 1]"
                )));
            }
        }
        let sum = self.train + self.validation + self.test;
        if (sum - 1.0).abs() > 1e-12 {
            return Err(CoreError::InvalidArgument(
                "split fractions must sum to 1.0".to_string(),
            ));
        }
        Ok(())
    }

    pub fn digest(&self) -> Digest {
        let mut h = CanonicalHasher::new("splits/v1");
        h.f64(self.train)
            .f64(self.validation)
            .f64(self.test)
            .u64(self.seed);
        h.finish()
    }
}

/// RegMix proposal configuration (`p.RegMix(...)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegMixSpec {
    pub seed: u64,
    pub prior_power: f64,
    pub min_concentration: f64,
    pub max_concentration: f64,
    pub concentration_steps: u32,
    pub minimum_weight: f64,
    pub oversample: u32,
}

impl Default for RegMixSpec {
    fn default() -> Self {
        Self {
            seed: 0,
            prior_power: 0.5,
            min_concentration: 0.1,
            max_concentration: 5.0,
            concentration_steps: 15,
            minimum_weight: 2e-4,
            oversample: 100,
        }
    }
}

impl RegMixSpec {
    pub fn validate(&self) -> Result<()> {
        for value in [
            self.prior_power,
            self.min_concentration,
            self.max_concentration,
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(CoreError::InvalidArgument(
                    "prior_power and concentration bounds must be positive and finite".to_string(),
                ));
            }
        }
        if self.min_concentration > self.max_concentration {
            return Err(CoreError::InvalidArgument(
                "min_concentration must not exceed max_concentration".to_string(),
            ));
        }
        if !self.minimum_weight.is_finite() || !(0.0..1.0).contains(&self.minimum_weight) {
            return Err(CoreError::InvalidArgument(
                "minimum_weight must be finite and in [0, 1)".to_string(),
            ));
        }
        if self.concentration_steps == 0 || self.oversample == 0 {
            return Err(CoreError::InvalidArgument(
                "concentration_steps and oversample must be positive".to_string(),
            ));
        }
        Ok(())
    }

    pub fn digest(&self) -> Digest {
        let mut h = CanonicalHasher::new("regmix/v1");
        h.u64(self.seed)
            .f64(self.prior_power)
            .f64(self.min_concentration)
            .f64(self.max_concentration)
            .u64(u64::from(self.concentration_steps))
            .f64(self.minimum_weight)
            .u64(u64::from(self.oversample));
        h.finish()
    }
}

/// Optional per-domain weight bounds and epoch limits (`p.Bounds(...)`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BoundsSpec {
    #[serde(default)]
    pub lower: BTreeMap<String, f64>,
    #[serde(default)]
    pub upper: BTreeMap<String, f64>,
    #[serde(default)]
    pub max_epochs: Option<u32>,
    #[serde(default)]
    pub reference_tokens: Option<u64>,
}

/// Domain definition for mixture stratification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DomainSpec {
    CorpusId,
    ObjectUri,
    ColumnTopClass(String),
    Assignments(BTreeMap<String, String>),
}

/// Packing configuration (`p.Concat(...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackingSpec {
    pub sequence_length: usize,
    pub separator: Option<u32>,
    pub pad_token: Option<u32>,
}

impl PackingSpec {
    pub fn validate(&self) -> Result<()> {
        if self.sequence_length == 0 {
            return Err(CoreError::InvalidArgument(
                "sequence_length must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_splits() {
        let valid = SplitsSpec {
            train: 0.9,
            validation: 0.05,
            test: 0.05,
            seed: 0,
        };
        assert!(valid.validate().is_ok());

        let invalid = SplitsSpec {
            train: 0.8,
            validation: 0.1,
            test: 0.2,
            seed: 0,
        };
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn validates_default_regmix() {
        let spec = RegMixSpec::default();
        assert!(spec.validate().is_ok());
        assert_eq!(spec.digest(), RegMixSpec::default().digest());
    }

    #[test]
    fn rejects_non_finite_filter_value() {
        let expr = FilterExpr {
            field: "quality.writing_style".to_string(),
            op: ComparisonOp::Ge,
            value: ScalarValue::Float(f64::NAN),
        };
        assert!(expr.validate().is_err());
    }
}
