//! Flat columnar enrichment storage, unified RoaringBitmap filtering, and column statistics.

use ahash::AHashSet;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::ir::{ComparisonOp, FilterExpr, ScalarValue};
use crate::snapshot::DocumentMeta;
use crate::store::{ColumnRecord, Store};

/// Projection applied to a vector/classification column during filtering or domain extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FieldProjection {
    #[default]
    Identity,
    TopClass,
    ClassProbability(String),
    Component(usize),
}

/// Typed columnar data aligned 1:1 with a snapshot's document ordinals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ColumnData {
    Int64(Vec<Option<i64>>),
    Uint64(Vec<Option<u64>>),
    Float64(Vec<Option<f64>>),
    Bool(Vec<Option<bool>>),
    Text(Vec<Option<String>>),
    Vector {
        width: usize,
        classes: Vec<String>,
        values: Vec<Option<Vec<f64>>>,
    },
}

impl ColumnData {
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Int64(_) => "int64",
            Self::Uint64(_) => "uint64",
            Self::Float64(_) => "float64",
            Self::Bool(_) => "bool",
            Self::Text(_) => "text",
            Self::Vector { .. } => "vector",
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Int64(v) => v.len(),
            Self::Uint64(v) => v.len(),
            Self::Float64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Text(v) => v.len(),
            Self::Vector { values, .. } => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Save a column to the content-addressed blob store and register it in SQLite.
    pub fn save(&self, store: &Store, snapshot_id: &str, field_name: &str) -> Result<ColumnRecord> {
        let bytes = serde_json::to_vec(self)?;
        let data_blob = store.blobs().put(&bytes)?;
        let meta_json = match self {
            Self::Vector { width, classes, .. } => {
                serde_json::to_string(&serde_json::json!({ "width": width, "classes": classes }))?
            }
            _ => "{}".to_string(),
        };
        let record = ColumnRecord {
            snapshot_id: snapshot_id.to_string(),
            field_name: field_name.to_string(),
            col_type: self.type_name().to_string(),
            data_blob,
            meta_json,
        };
        store.put_column(&record)?;
        Ok(record)
    }

    /// Load a previously saved column from the blob store.
    pub fn load(store: &Store, snapshot_id: &str, field_name: &str) -> Result<Option<Self>> {
        let Some(rec) = store.get_column(snapshot_id, field_name)? else {
            return Ok(None);
        };
        let bytes = store.blobs().get_bytes(&rec.data_blob)?;
        let col: Self = serde_json::from_slice(&bytes)?;
        Ok(Some(col))
    }

    /// Extract the top-class label string for every row of a classification vector column,
    /// or string values directly from a text column.
    pub fn top_class_labels(&self) -> Result<Vec<Option<String>>> {
        match self {
            Self::Text(values) => Ok(values.clone()),
            Self::Vector {
                classes, values, ..
            } => {
                if classes.is_empty() {
                    return Err(CoreError::InvalidArgument(
                        "vector column has no class labels".to_string(),
                    ));
                }
                let mut out = Vec::with_capacity(values.len());
                for row in values {
                    match row {
                        None => out.push(None),
                        Some(logits) => {
                            if logits.is_empty() {
                                out.push(None);
                                continue;
                            }
                            let mut best_idx = 0usize;
                            let mut best_val = f64::NEG_INFINITY;
                            for (i, &val) in logits.iter().enumerate() {
                                if val > best_val {
                                    best_val = val;
                                    best_idx = i;
                                }
                            }
                            out.push(classes.get(best_idx).cloned());
                        }
                    }
                }
                Ok(out)
            }
            _ => Err(CoreError::InvalidArgument(format!(
                "column of type {} does not provide string/class labels",
                self.type_name()
            ))),
        }
    }

    /// Compute softmax probability of `class_name` for row `idx` of a Vector column.
    pub fn class_probability(&self, idx: usize, class_name: &str) -> Result<Option<f64>> {
        let Self::Vector {
            classes, values, ..
        } = self
        else {
            return Err(CoreError::InvalidArgument(
                "class probability requires a vector column".to_string(),
            ));
        };
        let target = classes
            .iter()
            .position(|c| c == class_name)
            .ok_or_else(|| CoreError::InvalidArgument(format!("unknown class {class_name:?}")))?;
        let Some(logits) = values.get(idx).and_then(Option::as_ref) else {
            return Ok(None);
        };
        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denom: f64 = logits.iter().map(|&x| (x - max_logit).exp()).sum();
        if denom == 0.0 || !denom.is_finite() {
            return Ok(None);
        }
        Ok(Some((logits[target] - max_logit).exp() / denom))
    }

    /// Extract a scalar `f64` value for ordering/statistics if numeric.
    pub fn numeric_f64(&self, idx: usize) -> Option<f64> {
        match self {
            Self::Int64(v) => v.get(idx).and_then(|x| x.map(|n| n as f64)),
            Self::Uint64(v) => v.get(idx).and_then(|x| x.map(|n| n as f64)),
            Self::Float64(v) => v.get(idx).copied().flatten(),
            _ => None,
        }
    }
}

/// Numeric summary statistics over an active selection mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericSummary {
    pub count: u64,
    pub nulls: u64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub stddev: Option<f64>,
}

/// Compute numeric summary stats for `column` over the rows in `active`.
pub fn summarize_numeric(column: &ColumnData, active: &RoaringBitmap) -> Result<NumericSummary> {
    let mut count = 0u64;
    let mut nulls = 0u64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;

    for row in active.iter() {
        let idx = row as usize;
        match column.numeric_f64(idx) {
            Some(v) if v.is_finite() => {
                count += 1;
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
                sum += v;
                sum_sq += v * v;
            }
            _ => nulls += 1,
        }
    }

    if count == 0 {
        return Ok(NumericSummary {
            count: 0,
            nulls,
            min: None,
            max: None,
            mean: None,
            stddev: None,
        });
    }
    let mean = sum / count as f64;
    let variance = (sum_sq / count as f64 - mean * mean).max(0.0);
    Ok(NumericSummary {
        count,
        nulls,
        min: Some(min),
        max: Some(max),
        mean: Some(mean),
        stddev: Some(variance.sqrt()),
    })
}

/// Evaluate a scalar filter predicate over an active `RoaringBitmap` against intrinsic metadata or a column.
pub fn filter_mask(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    current_texts: Option<&[String]>,
    expr: &FilterExpr,
    projection: &FieldProjection,
    column: Option<&ColumnData>,
) -> Result<RoaringBitmap> {
    expr.validate()?;
    let mut out = RoaringBitmap::new();

    // Handle intrinsic fields without requiring a stored column.
    match expr.field.as_str() {
        "text.bytes" => {
            let rhs = scalar_as_f64(&expr.value)?;
            for row in active.iter() {
                let idx = row as usize;
                let lhs = if let Some(texts) = current_texts {
                    texts[idx].len() as f64
                } else {
                    docs[idx].byte_len as f64
                };
                if compare_f64(lhs, expr.op, rhs) {
                    out.insert(row);
                }
            }
            return Ok(out);
        }
        "text.characters" => {
            let rhs = scalar_as_f64(&expr.value)?;
            for row in active.iter() {
                let idx = row as usize;
                let lhs = if let Some(texts) = current_texts {
                    texts[idx].chars().count() as f64
                } else {
                    docs[idx].char_len as f64
                };
                if compare_f64(lhs, expr.op, rhs) {
                    out.insert(row);
                }
            }
            return Ok(out);
        }
        "object.uri" => {
            let rhs = scalar_as_str(&expr.value)?;
            for row in active.iter() {
                if compare_str(&docs[row as usize].source_key, expr.op, rhs) {
                    out.insert(row);
                }
            }
            return Ok(out);
        }
        "source.corpus_id" => {
            let rhs = scalar_as_str(&expr.value)?;
            for row in active.iter() {
                if compare_str(&docs[row as usize].corpus_id, expr.op, rhs) {
                    out.insert(row);
                }
            }
            return Ok(out);
        }
        _ => {}
    }

    let col = column.ok_or_else(|| {
        CoreError::NotFound(format!(
            "enrichment column {:?} has not been computed for this snapshot",
            expr.field
        ))
    })?;

    match (col, projection) {
        (ColumnData::Int64(vals), FieldProjection::Identity) => {
            let rhs = scalar_as_f64(&expr.value)?;
            for row in active.iter() {
                if let Some(v) = vals[row as usize]
                    && compare_f64(v as f64, expr.op, rhs)
                {
                    out.insert(row);
                }
            }
        }
        (ColumnData::Uint64(vals), FieldProjection::Identity) => {
            let rhs = scalar_as_f64(&expr.value)?;
            for row in active.iter() {
                if let Some(v) = vals[row as usize]
                    && compare_f64(v as f64, expr.op, rhs)
                {
                    out.insert(row);
                }
            }
        }
        (ColumnData::Float64(vals), FieldProjection::Identity) => {
            let rhs = scalar_as_f64(&expr.value)?;
            for row in active.iter() {
                if let Some(v) = vals[row as usize]
                    && v.is_finite()
                    && compare_f64(v, expr.op, rhs)
                {
                    out.insert(row);
                }
            }
        }
        (ColumnData::Bool(vals), FieldProjection::Identity) => {
            let ScalarValue::Bool(rhs) = expr.value else {
                return Err(CoreError::InvalidArgument(
                    "boolean field requires boolean comparison value".to_string(),
                ));
            };
            for row in active.iter() {
                if let Some(v) = vals[row as usize]
                    && match expr.op {
                        ComparisonOp::Eq => v == rhs,
                        ComparisonOp::Ne => v != rhs,
                        _ => false,
                    }
                {
                    out.insert(row);
                }
            }
        }
        (ColumnData::Text(vals), FieldProjection::Identity | FieldProjection::TopClass) => {
            let rhs = scalar_as_str(&expr.value)?;
            for row in active.iter() {
                if let Some(v) = vals[row as usize].as_deref()
                    && compare_str(v, expr.op, rhs)
                {
                    out.insert(row);
                }
            }
        }
        (ColumnData::Vector { .. }, FieldProjection::TopClass) => {
            let rhs = scalar_as_str(&expr.value)?;
            let labels = col.top_class_labels()?;
            for row in active.iter() {
                if let Some(lbl) = labels[row as usize].as_deref()
                    && compare_str(lbl, expr.op, rhs)
                {
                    out.insert(row);
                }
            }
        }
        (ColumnData::Vector { .. }, FieldProjection::ClassProbability(class_name)) => {
            let rhs = scalar_as_f64(&expr.value)?;
            for row in active.iter() {
                if let Some(prob) = col.class_probability(row as usize, class_name)?
                    && compare_f64(prob, expr.op, rhs)
                {
                    out.insert(row);
                }
            }
        }
        (ColumnData::Vector { values, .. }, FieldProjection::Component(comp)) => {
            let rhs = scalar_as_f64(&expr.value)?;
            for row in active.iter() {
                if let Some(vec) = values[row as usize].as_ref()
                    && let Some(&v) = vec.get(*comp)
                    && compare_f64(v, expr.op, rhs)
                {
                    out.insert(row);
                }
            }
        }
        _ => {
            return Err(CoreError::InvalidArgument(format!(
                "incompatible projection {:?} for column type {}",
                projection,
                col.type_name()
            )));
        }
    }

    Ok(out)
}

/// Filter `active` down to documents whose `id` is in `ids`.
pub fn filter_document_ids(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    ids: &[String],
) -> RoaringBitmap {
    let wanted: AHashSet<&str> = ids.iter().map(String::as_str).collect();
    let mut out = RoaringBitmap::new();
    for row in active.iter() {
        if wanted.contains(docs[row as usize].id.as_str()) {
            out.insert(row);
        }
    }
    out
}

fn scalar_as_f64(v: &ScalarValue) -> Result<f64> {
    match *v {
        ScalarValue::Int(n) => Ok(n as f64),
        ScalarValue::Uint(n) => Ok(n as f64),
        ScalarValue::Float(f) => Ok(f),
        _ => Err(CoreError::InvalidArgument(
            "expected numeric comparison value".to_string(),
        )),
    }
}

fn scalar_as_str(v: &ScalarValue) -> Result<&str> {
    match v {
        ScalarValue::Text(s) => Ok(s.as_str()),
        _ => Err(CoreError::InvalidArgument(
            "expected string comparison value".to_string(),
        )),
    }
}

fn compare_f64(lhs: f64, op: ComparisonOp, rhs: f64) -> bool {
    match op {
        ComparisonOp::Eq => lhs == rhs,
        ComparisonOp::Ne => lhs != rhs,
        ComparisonOp::Lt => lhs < rhs,
        ComparisonOp::Le => lhs <= rhs,
        ComparisonOp::Gt => lhs > rhs,
        ComparisonOp::Ge => lhs >= rhs,
    }
}

fn compare_str(lhs: &str, op: ComparisonOp, rhs: &str) -> bool {
    match op {
        ComparisonOp::Eq => lhs == rhs,
        ComparisonOp::Ne => lhs != rhs,
        ComparisonOp::Lt => lhs < rhs,
        ComparisonOp::Le => lhs <= rhs,
        ComparisonOp::Gt => lhs > rhs,
        ComparisonOp::Ge => lhs >= rhs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_docs() -> Vec<DocumentMeta> {
        vec![
            DocumentMeta {
                id: "id0".into(),
                corpus_id: "c0".into(),
                source_key: "a".into(),
                content_hash: "h0".into(),
                byte_len: 10,
                char_len: 10,
            },
            DocumentMeta {
                id: "id1".into(),
                corpus_id: "c0".into(),
                source_key: "b".into(),
                content_hash: "h1".into(),
                byte_len: 150,
                char_len: 150,
            },
        ]
    }

    #[test]
    fn filters_intrinsic_and_vector_columns() {
        let docs = sample_docs();
        let active: RoaringBitmap = (0..2).collect();
        let expr = FilterExpr {
            field: "text.characters".into(),
            op: ComparisonOp::Ge,
            value: ScalarValue::Int(100),
        };
        let mask = filter_mask(
            &active,
            &docs,
            None,
            &expr,
            &FieldProjection::Identity,
            None,
        )
        .unwrap();
        assert_eq!(mask.iter().collect::<Vec<_>>(), vec![1]);

        let col = ColumnData::Vector {
            width: 2,
            classes: vec!["Science".into(), "Travel".into()],
            values: vec![Some(vec![10.0, 0.0]), Some(vec![0.0, 10.0])],
        };
        let top_expr = FilterExpr {
            field: "weborganizer.topic".into(),
            op: ComparisonOp::Eq,
            value: ScalarValue::Text("Travel".into()),
        };
        let mask2 = filter_mask(
            &active,
            &docs,
            None,
            &top_expr,
            &FieldProjection::TopClass,
            Some(&col),
        )
        .unwrap();
        assert_eq!(mask2.iter().collect::<Vec<_>>(), vec![1]);
    }
}
