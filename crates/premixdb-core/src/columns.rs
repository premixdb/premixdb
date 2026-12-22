//! Flat binary mmap'd columnar enrichment storage, RoaringBitmap filtering, and column statistics.

use ahash::{AHashMap, AHashSet};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::ir::{ComparisonOp, FilterExpr, ScalarValue};
use crate::snapshot::DocumentMeta;
use crate::store::{ColumnRecord, MappedBlob, Store};

const COL_MAGIC: &[u8; 8] = b"PMXCOL1\0";
const TAG_INT64: u8 = 1;
const TAG_UINT64: u8 = 2;
const TAG_FLOAT64: u8 = 3;
const TAG_BOOL: u8 = 4;
const TAG_TEXT_DICT: u8 = 5;
const TAG_VECTOR: u8 = 6;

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

#[inline]
fn bit_is_set(bitset: &[u8], idx: usize) -> bool {
    (bitset[idx >> 3] & (1u8 << (idx & 7))) != 0
}

#[inline]
fn set_bit(bitset: &mut [u8], idx: usize) {
    bitset[idx >> 3] |= 1u8 << (idx & 7);
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: &mut usize) -> Result<u32> {
    if *offset + 4 > bytes.len() {
        return Err(CoreError::Integrity(
            "unexpected EOF reading u32 in binary column".to_string(),
        ));
    }
    let v = u32::from_le_bytes(bytes[*offset..*offset + 4].try_into().unwrap());
    *offset += 4;
    Ok(v)
}

fn read_str_table(bytes: &[u8], offset: &mut usize, count: usize) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = read_u32_le(bytes, offset)? as usize;
        if *offset + len > bytes.len() {
            return Err(CoreError::Integrity(
                "unexpected EOF reading string in binary column".to_string(),
            ));
        }
        let s = std::str::from_utf8(&bytes[*offset..*offset + len]).map_err(|err| {
            CoreError::Integrity(format!("invalid UTF-8 in binary column: {err}"))
        })?;
        *offset += len;
        out.push(s.to_string());
    }
    Ok(out)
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

    /// Encode this column into the flat binary `PMXCOL1` layout suitable for direct mmap scans.
    pub fn to_binary(&self) -> Vec<u8> {
        let len = self.len();
        let len_u32 = u32::try_from(len).expect("column length exceeds u32::MAX");
        let bitset_len = len.div_ceil(8);
        let mut buf = Vec::new();
        buf.extend_from_slice(COL_MAGIC);

        match self {
            Self::Int64(vals) => {
                buf.reserve(5 + bitset_len + len * 8);
                buf.push(TAG_INT64);
                buf.extend_from_slice(&len_u32.to_le_bytes());
                let bs_start = buf.len();
                buf.resize(bs_start + bitset_len, 0);
                for (i, v) in vals.iter().enumerate() {
                    if let Some(n) = v {
                        set_bit(&mut buf[bs_start..], i);
                        buf.extend_from_slice(&n.to_le_bytes());
                    } else {
                        buf.extend_from_slice(&0i64.to_le_bytes());
                    }
                }
            }
            Self::Uint64(vals) => {
                buf.reserve(5 + bitset_len + len * 8);
                buf.push(TAG_UINT64);
                buf.extend_from_slice(&len_u32.to_le_bytes());
                let bs_start = buf.len();
                buf.resize(bs_start + bitset_len, 0);
                for (i, v) in vals.iter().enumerate() {
                    if let Some(n) = v {
                        set_bit(&mut buf[bs_start..], i);
                        buf.extend_from_slice(&n.to_le_bytes());
                    } else {
                        buf.extend_from_slice(&0u64.to_le_bytes());
                    }
                }
            }
            Self::Float64(vals) => {
                buf.reserve(5 + bitset_len + len * 8);
                buf.push(TAG_FLOAT64);
                buf.extend_from_slice(&len_u32.to_le_bytes());
                let bs_start = buf.len();
                buf.resize(bs_start + bitset_len, 0);
                for (i, v) in vals.iter().enumerate() {
                    if let Some(n) = v {
                        set_bit(&mut buf[bs_start..], i);
                        buf.extend_from_slice(&n.to_le_bytes());
                    } else {
                        buf.extend_from_slice(&0f64.to_le_bytes());
                    }
                }
            }
            Self::Bool(vals) => {
                buf.reserve(5 + bitset_len * 2);
                buf.push(TAG_BOOL);
                buf.extend_from_slice(&len_u32.to_le_bytes());
                let valid_start = buf.len();
                buf.resize(valid_start + bitset_len * 2, 0);
                for (i, v) in vals.iter().enumerate() {
                    if let Some(b) = v {
                        set_bit(&mut buf[valid_start..valid_start + bitset_len], i);
                        if *b {
                            set_bit(&mut buf[valid_start + bitset_len..], i);
                        }
                    }
                }
            }
            Self::Text(vals) => {
                buf.push(TAG_TEXT_DICT);
                buf.extend_from_slice(&len_u32.to_le_bytes());
                let bs_start = buf.len();
                buf.resize(bs_start + bitset_len, 0);

                // Dictionary-encode unique UTF-8 strings into contiguous u32 codes.
                let mut dict_map: AHashMap<&str, u32> = AHashMap::new();
                let mut dict: Vec<&str> = Vec::new();
                let mut codes: Vec<u32> = Vec::with_capacity(len);
                for (i, v) in vals.iter().enumerate() {
                    if let Some(s) = v {
                        set_bit(&mut buf[bs_start..], i);
                        let code = match dict_map.get(s.as_str()) {
                            Some(&c) => c,
                            None => {
                                let c = u32::try_from(dict.len()).expect("dictionary exceeds u32");
                                dict.push(s.as_str());
                                dict_map.insert(s.as_str(), c);
                                c
                            }
                        };
                        codes.push(code);
                    } else {
                        codes.push(0);
                    }
                }
                buf.extend_from_slice(&(dict.len() as u32).to_le_bytes());
                for s in &dict {
                    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
                    buf.extend_from_slice(s.as_bytes());
                }
                buf.reserve(codes.len() * 4);
                for code in codes {
                    buf.extend_from_slice(&code.to_le_bytes());
                }
            }
            Self::Vector {
                width,
                classes,
                values,
            } => {
                buf.push(TAG_VECTOR);
                buf.extend_from_slice(&len_u32.to_le_bytes());
                let bs_start = buf.len();
                buf.resize(bs_start + bitset_len, 0);
                buf.extend_from_slice(&(*width as u32).to_le_bytes());
                buf.extend_from_slice(&(classes.len() as u32).to_le_bytes());
                for c in classes {
                    buf.extend_from_slice(&(c.len() as u32).to_le_bytes());
                    buf.extend_from_slice(c.as_bytes());
                }
                buf.reserve(len * width * 8);
                for (i, row) in values.iter().enumerate() {
                    if let Some(vec) = row {
                        set_bit(&mut buf[bs_start..], i);
                        for j in 0..*width {
                            let val = vec.get(j).copied().unwrap_or(0.0);
                            buf.extend_from_slice(&val.to_le_bytes());
                        }
                    } else {
                        for _ in 0..*width {
                            buf.extend_from_slice(&0f64.to_le_bytes());
                        }
                    }
                }
            }
        }
        buf
    }

    /// Decode a column from either flat binary `PMXCOL1` or legacy JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < COL_MAGIC.len() || &bytes[..COL_MAGIC.len()] != COL_MAGIC {
            return Ok(serde_json::from_slice(bytes)?);
        }
        let mut pos = COL_MAGIC.len();
        if pos >= bytes.len() {
            return Err(CoreError::Integrity("truncated binary column".to_string()));
        }
        let tag = bytes[pos];
        pos += 1;
        let len = read_u32_le(bytes, &mut pos)? as usize;
        let bitset_len = len.div_ceil(8);
        if pos + bitset_len > bytes.len() {
            return Err(CoreError::Integrity(
                "truncated validity bitset in binary column".to_string(),
            ));
        }
        let valid = &bytes[pos..pos + bitset_len];
        pos += bitset_len;

        match tag {
            TAG_INT64 => {
                if pos + len * 8 != bytes.len() {
                    return Err(CoreError::Integrity("invalid int64 column length".into()));
                }
                let data = &bytes[pos..];
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    if bit_is_set(valid, i) {
                        let v = i64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
                        out.push(Some(v));
                    } else {
                        out.push(None);
                    }
                }
                Ok(Self::Int64(out))
            }
            TAG_UINT64 => {
                if pos + len * 8 != bytes.len() {
                    return Err(CoreError::Integrity("invalid uint64 column length".into()));
                }
                let data = &bytes[pos..];
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    if bit_is_set(valid, i) {
                        let v = u64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
                        out.push(Some(v));
                    } else {
                        out.push(None);
                    }
                }
                Ok(Self::Uint64(out))
            }
            TAG_FLOAT64 => {
                if pos + len * 8 != bytes.len() {
                    return Err(CoreError::Integrity("invalid float64 column length".into()));
                }
                let data = &bytes[pos..];
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    if bit_is_set(valid, i) {
                        let v = f64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
                        out.push(Some(v));
                    } else {
                        out.push(None);
                    }
                }
                Ok(Self::Float64(out))
            }
            TAG_BOOL => {
                if pos + bitset_len != bytes.len() {
                    return Err(CoreError::Integrity("invalid bool column length".into()));
                }
                let vals = &bytes[pos..pos + bitset_len];
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    if bit_is_set(valid, i) {
                        out.push(Some(bit_is_set(vals, i)));
                    } else {
                        out.push(None);
                    }
                }
                Ok(Self::Bool(out))
            }
            TAG_TEXT_DICT => {
                let dict_len = read_u32_le(bytes, &mut pos)? as usize;
                let dict = read_str_table(bytes, &mut pos, dict_len)?;
                if pos + len * 4 != bytes.len() {
                    return Err(CoreError::Integrity("invalid text column length".into()));
                }
                let codes = &bytes[pos..];
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    if bit_is_set(valid, i) {
                        let code = u32::from_le_bytes(codes[i * 4..i * 4 + 4].try_into().unwrap())
                            as usize;
                        let s = dict.get(code).ok_or_else(|| {
                            CoreError::Integrity(format!("dictionary code {code} out of bounds"))
                        })?;
                        out.push(Some(s.clone()));
                    } else {
                        out.push(None);
                    }
                }
                Ok(Self::Text(out))
            }
            TAG_VECTOR => {
                let width = read_u32_le(bytes, &mut pos)? as usize;
                let num_classes = read_u32_le(bytes, &mut pos)? as usize;
                let classes = read_str_table(bytes, &mut pos, num_classes)?;
                let expected = len
                    .checked_mul(width)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(|| CoreError::Integrity("vector column size overflow".into()))?;
                if pos + expected != bytes.len() {
                    return Err(CoreError::Integrity("invalid vector column length".into()));
                }
                let data = &bytes[pos..];
                let mut values = Vec::with_capacity(len);
                for i in 0..len {
                    if bit_is_set(valid, i) {
                        let base = i * width * 8;
                        let mut row = Vec::with_capacity(width);
                        for j in 0..width {
                            let off = base + j * 8;
                            row.push(f64::from_le_bytes(data[off..off + 8].try_into().unwrap()));
                        }
                        values.push(Some(row));
                    } else {
                        values.push(None);
                    }
                }
                Ok(Self::Vector {
                    width,
                    classes,
                    values,
                })
            }
            other => Err(CoreError::Integrity(format!(
                "unknown binary column type tag {other}"
            ))),
        }
    }

    /// Save a column in flat binary format to the content-addressed blob store and register it in SQLite.
    pub fn save(&self, store: &Store, snapshot_id: &str, field_name: &str) -> Result<ColumnRecord> {
        let bytes = self.to_binary();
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

    /// Load a previously saved column from the blob store (supports flat binary and legacy JSON).
    pub fn load(store: &Store, snapshot_id: &str, field_name: &str) -> Result<Option<Self>> {
        let Some(rec) = store.get_column(snapshot_id, field_name)? else {
            return Ok(None);
        };
        let blob = store.blobs().get_mmap(&rec.data_blob)?;
        let col = Self::from_bytes(blob.as_bytes())?;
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
        Ok(softmax_prob(logits, target))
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

#[inline]
fn softmax_prob(logits: &[f64], target: usize) -> Option<f64> {
    if logits.is_empty() || target >= logits.len() {
        return None;
    }
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let denom: f64 = logits.iter().map(|&x| (x - max_logit).exp()).sum();
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    Some((logits[target] - max_logit).exp() / denom)
}

/// Zero-copy mmap view over a persisted `PMXCOL1` flat binary column for direct scanning.
pub struct MappedColumn {
    blob: MappedBlob,
    tag: u8,
    len: usize,
    valid_start: usize,
    valid_end: usize,
    data_start: usize,
    dict: Vec<String>,
    width: usize,
    classes: Vec<String>,
}

impl MappedColumn {
    /// Open a persisted column as a zero-copy mmap view (converting legacy JSON only if needed).
    pub fn load(store: &Store, snapshot_id: &str, field_name: &str) -> Result<Option<Self>> {
        let Some(rec) = store.get_column(snapshot_id, field_name)? else {
            return Ok(None);
        };
        let blob = store.blobs().get_mmap(&rec.data_blob)?;
        Self::from_blob(blob).map(Some)
    }

    /// Parse header offsets for a `PMXCOL1` mapped blob without copying its payload array.
    pub fn from_blob(blob: MappedBlob) -> Result<Self> {
        let bytes = blob.as_bytes();
        if bytes.len() < COL_MAGIC.len() + 5 || &bytes[..COL_MAGIC.len()] != COL_MAGIC {
            return Err(CoreError::Integrity(
                "blob is not a PMXCOL1 binary column".to_string(),
            ));
        }
        let mut pos = COL_MAGIC.len();
        let tag = bytes[pos];
        pos += 1;
        let len = read_u32_le(bytes, &mut pos)? as usize;
        let bitset_len = len.div_ceil(8);
        let valid_start = pos;
        let valid_end = pos + bitset_len;
        if valid_end > bytes.len() {
            return Err(CoreError::Integrity(
                "truncated validity bitset in PMXCOL1 column".to_string(),
            ));
        }
        pos = valid_end;

        let mut dict = Vec::new();
        let mut width = 0usize;
        let mut classes = Vec::new();

        match tag {
            TAG_INT64 | TAG_UINT64 | TAG_FLOAT64 => {
                if pos + len * 8 != bytes.len() {
                    return Err(CoreError::Integrity(
                        "invalid numeric PMXCOL1 payload size".into(),
                    ));
                }
            }
            TAG_BOOL => {
                if pos + bitset_len != bytes.len() {
                    return Err(CoreError::Integrity(
                        "invalid bool PMXCOL1 payload size".into(),
                    ));
                }
            }
            TAG_TEXT_DICT => {
                let dict_len = read_u32_le(bytes, &mut pos)? as usize;
                dict = read_str_table(bytes, &mut pos, dict_len)?;
                if pos + len * 4 != bytes.len() {
                    return Err(CoreError::Integrity(
                        "invalid dict-text PMXCOL1 payload size".into(),
                    ));
                }
            }
            TAG_VECTOR => {
                width = read_u32_le(bytes, &mut pos)? as usize;
                let num_classes = read_u32_le(bytes, &mut pos)? as usize;
                classes = read_str_table(bytes, &mut pos, num_classes)?;
                let expected = len
                    .checked_mul(width)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(|| CoreError::Integrity("vector PMXCOL1 overflow".into()))?;
                if pos + expected != bytes.len() {
                    return Err(CoreError::Integrity(
                        "invalid vector PMXCOL1 payload size".into(),
                    ));
                }
            }
            other => {
                return Err(CoreError::Integrity(format!(
                    "unknown PMXCOL1 type tag {other}"
                )));
            }
        }

        Ok(Self {
            blob,
            tag,
            len,
            valid_start,
            valid_end,
            data_start: pos,
            dict,
            width,
            classes,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_numeric(&self) -> bool {
        matches!(self.tag, TAG_INT64 | TAG_UINT64 | TAG_FLOAT64)
    }

    pub fn type_name(&self) -> &'static str {
        match self.tag {
            TAG_INT64 => "int64",
            TAG_UINT64 => "uint64",
            TAG_FLOAT64 => "float64",
            TAG_BOOL => "bool",
            TAG_TEXT_DICT => "text",
            TAG_VECTOR => "vector",
            _ => "unknown",
        }
    }

    #[inline]
    fn valid_bytes(&self) -> &[u8] {
        &self.blob.as_bytes()[self.valid_start..self.valid_end]
    }

    #[inline]
    fn data_bytes(&self) -> &[u8] {
        &self.blob.as_bytes()[self.data_start..]
    }

    /// Directly evaluate a filter predicate over the mmap'd binary column into a `RoaringBitmap`.
    pub fn filter_mask(
        &self,
        active: &RoaringBitmap,
        expr: &FilterExpr,
        projection: &FieldProjection,
    ) -> Result<RoaringBitmap> {
        expr.validate()?;
        let valid = self.valid_bytes();
        let data = self.data_bytes();
        let full_dense = active.len() == self.len as u64;

        match (self.tag, projection) {
            (TAG_INT64, FieldProjection::Identity) => {
                let mut matched = Vec::new();
                if let Some(rhs_i128) = scalar_as_exact_i128(&expr.value) {
                    if full_dense {
                        for (i, chunk) in data.chunks_exact(8).enumerate() {
                            if bit_is_set(valid, i) {
                                let v = i64::from_le_bytes(chunk.try_into().unwrap()) as i128;
                                if compare_ord(v, expr.op, rhs_i128) {
                                    matched.push(i as u32);
                                }
                            }
                        }
                    } else {
                        for row in active.iter() {
                            let i = row as usize;
                            if bit_is_set(valid, i) {
                                let v =
                                    i64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap())
                                        as i128;
                                if compare_ord(v, expr.op, rhs_i128) {
                                    matched.push(row);
                                }
                            }
                        }
                    }
                } else {
                    let rhs = scalar_as_f64(&expr.value)?;
                    for row in active.iter() {
                        let i = row as usize;
                        if bit_is_set(valid, i) {
                            let v = i64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap())
                                as f64;
                            if compare_f64(v, expr.op, rhs) {
                                matched.push(row);
                            }
                        }
                    }
                }
                Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
            }
            (TAG_UINT64, FieldProjection::Identity) => {
                let mut matched = Vec::new();
                if let Some(rhs_i128) = scalar_as_exact_i128(&expr.value) {
                    if full_dense {
                        for (i, chunk) in data.chunks_exact(8).enumerate() {
                            if bit_is_set(valid, i) {
                                let v = u64::from_le_bytes(chunk.try_into().unwrap()) as i128;
                                if compare_ord(v, expr.op, rhs_i128) {
                                    matched.push(i as u32);
                                }
                            }
                        }
                    } else {
                        for row in active.iter() {
                            let i = row as usize;
                            if bit_is_set(valid, i) {
                                let v =
                                    u64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap())
                                        as i128;
                                if compare_ord(v, expr.op, rhs_i128) {
                                    matched.push(row);
                                }
                            }
                        }
                    }
                } else {
                    let rhs = scalar_as_f64(&expr.value)?;
                    for row in active.iter() {
                        let i = row as usize;
                        if bit_is_set(valid, i) {
                            let v = u64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap())
                                as f64;
                            if compare_f64(v, expr.op, rhs) {
                                matched.push(row);
                            }
                        }
                    }
                }
                Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
            }
            (TAG_FLOAT64, FieldProjection::Identity) => {
                let rhs = scalar_as_f64(&expr.value)?;
                let mut matched = Vec::new();
                if full_dense {
                    for (i, chunk) in data.chunks_exact(8).enumerate() {
                        if bit_is_set(valid, i) {
                            let v = f64::from_le_bytes(chunk.try_into().unwrap());
                            if v.is_finite() && compare_f64(v, expr.op, rhs) {
                                matched.push(i as u32);
                            }
                        }
                    }
                } else {
                    for row in active.iter() {
                        let i = row as usize;
                        if bit_is_set(valid, i) {
                            let v = f64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
                            if v.is_finite() && compare_f64(v, expr.op, rhs) {
                                matched.push(row);
                            }
                        }
                    }
                }
                Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
            }
            (TAG_BOOL, FieldProjection::Identity) => {
                let ScalarValue::Bool(rhs) = expr.value else {
                    return Err(CoreError::InvalidArgument(
                        "boolean field requires boolean comparison value".to_string(),
                    ));
                };
                let mut matched = Vec::new();
                for row in active.iter() {
                    let i = row as usize;
                    if bit_is_set(valid, i) {
                        let v = bit_is_set(data, i);
                        let ok = match expr.op {
                            ComparisonOp::Eq => v == rhs,
                            ComparisonOp::Ne => v != rhs,
                            _ => false,
                        };
                        if ok {
                            matched.push(row);
                        }
                    }
                }
                Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
            }
            (TAG_TEXT_DICT, FieldProjection::Identity | FieldProjection::TopClass) => {
                let rhs = scalar_as_str(&expr.value)?;
                // Evaluate predicate once per dictionary entry, then scan u32 codes.
                let code_matches: Vec<bool> = self
                    .dict
                    .iter()
                    .map(|s| compare_str(s.as_str(), expr.op, rhs))
                    .collect();
                let mut matched = Vec::new();
                if full_dense {
                    for (i, chunk) in data.chunks_exact(4).enumerate() {
                        if bit_is_set(valid, i) {
                            let code = u32::from_le_bytes(chunk.try_into().unwrap()) as usize;
                            if code_matches.get(code).copied().unwrap_or(false) {
                                matched.push(i as u32);
                            }
                        }
                    }
                } else {
                    for row in active.iter() {
                        let i = row as usize;
                        if bit_is_set(valid, i) {
                            let code =
                                u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap())
                                    as usize;
                            if code_matches.get(code).copied().unwrap_or(false) {
                                matched.push(row);
                            }
                        }
                    }
                }
                Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
            }
            (TAG_VECTOR, FieldProjection::TopClass) => {
                if self.classes.is_empty() {
                    return Err(CoreError::InvalidArgument(
                        "vector column has no class labels".to_string(),
                    ));
                }
                let rhs = scalar_as_str(&expr.value)?;
                let class_matches: Vec<bool> = self
                    .classes
                    .iter()
                    .map(|c| compare_str(c.as_str(), expr.op, rhs))
                    .collect();
                let mut matched = Vec::new();
                let w = self.width;
                for row in active.iter() {
                    let i = row as usize;
                    if bit_is_set(valid, i) && w > 0 {
                        let base = i * w * 8;
                        let mut best_idx = 0usize;
                        let mut best_val = f64::NEG_INFINITY;
                        for j in 0..w {
                            let off = base + j * 8;
                            let val = f64::from_le_bytes(data[off..off + 8].try_into().unwrap());
                            if val > best_val {
                                best_val = val;
                                best_idx = j;
                            }
                        }
                        if class_matches.get(best_idx).copied().unwrap_or(false) {
                            matched.push(row);
                        }
                    }
                }
                Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
            }
            (TAG_VECTOR, FieldProjection::ClassProbability(class_name)) => {
                let target = self
                    .classes
                    .iter()
                    .position(|c| c == class_name)
                    .ok_or_else(|| {
                        CoreError::InvalidArgument(format!("unknown class {class_name:?}"))
                    })?;
                let rhs = scalar_as_f64(&expr.value)?;
                let mut matched = Vec::new();
                let w = self.width;
                let mut logits = vec![0.0f64; w];
                for row in active.iter() {
                    let i = row as usize;
                    if bit_is_set(valid, i) && w > 0 {
                        let base = i * w * 8;
                        for (j, slot) in logits.iter_mut().enumerate() {
                            let off = base + j * 8;
                            *slot = f64::from_le_bytes(data[off..off + 8].try_into().unwrap());
                        }
                        if let Some(prob) = softmax_prob(&logits, target)
                            && compare_f64(prob, expr.op, rhs)
                        {
                            matched.push(row);
                        }
                    }
                }
                Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
            }
            (TAG_VECTOR, FieldProjection::Component(comp)) => {
                let rhs = scalar_as_f64(&expr.value)?;
                let mut matched = Vec::new();
                let w = self.width;
                if *comp < w {
                    for row in active.iter() {
                        let i = row as usize;
                        if bit_is_set(valid, i) {
                            let off = (i * w + *comp) * 8;
                            let v = f64::from_le_bytes(data[off..off + 8].try_into().unwrap());
                            if compare_f64(v, expr.op, rhs) {
                                matched.push(row);
                            }
                        }
                    }
                }
                Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
            }
            _ => Err(CoreError::InvalidArgument(format!(
                "incompatible projection {:?} for column type {}",
                projection,
                self.type_name()
            ))),
        }
    }

    /// Summarize numeric values directly from the mmap'd binary column.
    pub fn summarize_numeric(&self, active: &RoaringBitmap) -> NumericSummary {
        let valid = self.valid_bytes();
        let data = self.data_bytes();
        let mut count = 0u64;
        let mut nulls = 0u64;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;

        for row in active.iter() {
            let i = row as usize;
            if i >= self.len || !bit_is_set(valid, i) {
                nulls += 1;
                continue;
            }
            let val = match self.tag {
                TAG_INT64 => {
                    Some(i64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap()) as f64)
                }
                TAG_UINT64 => {
                    Some(u64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap()) as f64)
                }
                TAG_FLOAT64 => Some(f64::from_le_bytes(
                    data[i * 8..i * 8 + 8].try_into().unwrap(),
                )),
                _ => None,
            };
            match val {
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
        finalize_summary(count, nulls, min, max, sum, sum_sq)
    }

    /// Materialize the owned `ColumnData` (used when concatenating columns across union snapshots).
    pub fn to_column_data(&self) -> Result<ColumnData> {
        ColumnData::from_bytes(self.blob.as_bytes())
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

fn finalize_summary(
    count: u64,
    nulls: u64,
    min: f64,
    max: f64,
    sum: f64,
    sum_sq: f64,
) -> NumericSummary {
    if count == 0 {
        return NumericSummary {
            count: 0,
            nulls,
            min: None,
            max: None,
            mean: None,
            stddev: None,
        };
    }
    let mean = sum / count as f64;
    let variance = (sum_sq / count as f64 - mean * mean).max(0.0);
    NumericSummary {
        count,
        nulls,
        min: Some(min),
        max: Some(max),
        mean: Some(mean),
        stddev: Some(variance.sqrt()),
    }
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

    Ok(finalize_summary(count, nulls, min, max, sum, sum_sq))
}

/// Fast SIMD-friendly scan over a contiguous little-endian `u64` array (e.g. mmap'd byte/char lengths).
pub fn filter_u64_le_bytes(
    active: &RoaringBitmap,
    raw_u64_le: &[u8],
    expr: &FilterExpr,
) -> Result<RoaringBitmap> {
    expr.validate()?;
    let n = raw_u64_le.len() / 8;
    let full_dense = active.len() == n as u64;
    let mut matched = Vec::new();

    if let Some(rhs_i128) = scalar_as_exact_i128(&expr.value) {
        if full_dense {
            for (i, chunk) in raw_u64_le.chunks_exact(8).enumerate() {
                let v = u64::from_le_bytes(chunk.try_into().unwrap()) as i128;
                if compare_ord(v, expr.op, rhs_i128) {
                    matched.push(i as u32);
                }
            }
        } else {
            for row in active.iter() {
                let i = row as usize;
                let v =
                    u64::from_le_bytes(raw_u64_le[i * 8..i * 8 + 8].try_into().unwrap()) as i128;
                if compare_ord(v, expr.op, rhs_i128) {
                    matched.push(row);
                }
            }
        }
    } else {
        let rhs = scalar_as_f64(&expr.value)?;
        if full_dense {
            for (i, chunk) in raw_u64_le.chunks_exact(8).enumerate() {
                let v = u64::from_le_bytes(chunk.try_into().unwrap()) as f64;
                if compare_f64(v, expr.op, rhs) {
                    matched.push(i as u32);
                }
            }
        } else {
            for row in active.iter() {
                let i = row as usize;
                let v = u64::from_le_bytes(raw_u64_le[i * 8..i * 8 + 8].try_into().unwrap()) as f64;
                if compare_f64(v, expr.op, rhs) {
                    matched.push(row);
                }
            }
        }
    }
    Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
}

/// Fast summary over a contiguous little-endian `u64` array and active bitmap; returns `(summary, total_sum)`.
pub fn summarize_u64_le_bytes(active: &RoaringBitmap, raw_u64_le: &[u8]) -> (NumericSummary, u64) {
    let mut count = 0u64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut total_u64 = 0u64;

    for row in active.iter() {
        let i = row as usize;
        let u = u64::from_le_bytes(raw_u64_le[i * 8..i * 8 + 8].try_into().unwrap());
        total_u64 += u;
        let v = u as f64;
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

    (finalize_summary(count, 0, min, max, sum, sum_sq), total_u64)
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
    let mut matched = Vec::new();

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
                    matched.push(row);
                }
            }
            return Ok(RoaringBitmap::from_sorted_iter(matched).unwrap());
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
                    matched.push(row);
                }
            }
            return Ok(RoaringBitmap::from_sorted_iter(matched).unwrap());
        }
        "object.uri" => {
            let rhs = scalar_as_str(&expr.value)?;
            for row in active.iter() {
                if compare_str(&docs[row as usize].source_key, expr.op, rhs) {
                    matched.push(row);
                }
            }
            return Ok(RoaringBitmap::from_sorted_iter(matched).unwrap());
        }
        "source.corpus_id" => {
            let rhs = scalar_as_str(&expr.value)?;
            for row in active.iter() {
                if compare_str(&docs[row as usize].corpus_id, expr.op, rhs) {
                    matched.push(row);
                }
            }
            return Ok(RoaringBitmap::from_sorted_iter(matched).unwrap());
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
            if let Some(rhs) = scalar_as_exact_i128(&expr.value) {
                for row in active.iter() {
                    if let Some(v) = vals[row as usize]
                        && compare_ord(v as i128, expr.op, rhs)
                    {
                        matched.push(row);
                    }
                }
            } else {
                let rhs = scalar_as_f64(&expr.value)?;
                for row in active.iter() {
                    if let Some(v) = vals[row as usize]
                        && compare_f64(v as f64, expr.op, rhs)
                    {
                        matched.push(row);
                    }
                }
            }
        }
        (ColumnData::Uint64(vals), FieldProjection::Identity) => {
            if let Some(rhs) = scalar_as_exact_i128(&expr.value) {
                for row in active.iter() {
                    if let Some(v) = vals[row as usize]
                        && compare_ord(v as i128, expr.op, rhs)
                    {
                        matched.push(row);
                    }
                }
            } else {
                let rhs = scalar_as_f64(&expr.value)?;
                for row in active.iter() {
                    if let Some(v) = vals[row as usize]
                        && compare_f64(v as f64, expr.op, rhs)
                    {
                        matched.push(row);
                    }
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
                    matched.push(row);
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
                    matched.push(row);
                }
            }
        }
        (ColumnData::Text(vals), FieldProjection::Identity | FieldProjection::TopClass) => {
            let rhs = scalar_as_str(&expr.value)?;
            for row in active.iter() {
                if let Some(v) = vals[row as usize].as_deref()
                    && compare_str(v, expr.op, rhs)
                {
                    matched.push(row);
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
                    matched.push(row);
                }
            }
        }
        (ColumnData::Vector { .. }, FieldProjection::ClassProbability(class_name)) => {
            let rhs = scalar_as_f64(&expr.value)?;
            for row in active.iter() {
                if let Some(prob) = col.class_probability(row as usize, class_name)?
                    && compare_f64(prob, expr.op, rhs)
                {
                    matched.push(row);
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
                    matched.push(row);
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

    Ok(RoaringBitmap::from_sorted_iter(matched).unwrap())
}

/// Filter `active` down to documents whose `id` is in `ids`.
pub fn filter_document_ids(
    active: &RoaringBitmap,
    docs: &[DocumentMeta],
    ids: &[String],
) -> RoaringBitmap {
    let wanted: AHashSet<&str> = ids.iter().map(String::as_str).collect();
    let mut matched = Vec::new();
    for row in active.iter() {
        if wanted.contains(docs[row as usize].id.as_str()) {
            matched.push(row);
        }
    }
    RoaringBitmap::from_sorted_iter(matched).unwrap()
}

fn scalar_as_exact_i128(v: &ScalarValue) -> Option<i128> {
    match *v {
        ScalarValue::Int(n) => Some(n as i128),
        ScalarValue::Uint(n) => Some(n as i128),
        _ => None,
    }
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

#[inline]
fn compare_ord<T: Ord>(lhs: T, op: ComparisonOp, rhs: T) -> bool {
    match op {
        ComparisonOp::Eq => lhs == rhs,
        ComparisonOp::Ne => lhs != rhs,
        ComparisonOp::Lt => lhs < rhs,
        ComparisonOp::Le => lhs <= rhs,
        ComparisonOp::Gt => lhs > rhs,
        ComparisonOp::Ge => lhs >= rhs,
    }
}

#[inline]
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

#[inline]
fn compare_str(lhs: &str, op: ComparisonOp, rhs: &str) -> bool {
    compare_ord(lhs, op, rhs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "premixdb-col-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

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

    #[test]
    fn flat_binary_column_roundtrip_and_mmap_filtering() {
        let dir = temp_dir("binary");
        let store = Store::open(&dir, false).unwrap();

        let cols: Vec<(&str, ColumnData)> = vec![
            (
                "i64",
                ColumnData::Int64(vec![Some(-5), None, Some((1i64 << 54) + 1)]),
            ),
            ("u64", ColumnData::Uint64(vec![Some(10), Some(200), None])),
            (
                "f64",
                ColumnData::Float64(vec![Some(0.25), Some(0.9), None]),
            ),
            (
                "bool",
                ColumnData::Bool(vec![Some(true), Some(false), None]),
            ),
            (
                "text",
                ColumnData::Text(vec![
                    Some("en".into()),
                    Some("fr".into()),
                    Some("en".into()),
                ]),
            ),
            (
                "vec",
                ColumnData::Vector {
                    width: 2,
                    classes: vec!["Science".into(), "Travel".into()],
                    values: vec![Some(vec![10.0, 0.0]), None, Some(vec![0.0, 10.0])],
                },
            ),
        ];

        for (name, col) in &cols {
            let bytes = col.to_binary();
            assert_eq!(&bytes[..8], COL_MAGIC);
            let decoded = ColumnData::from_bytes(&bytes).unwrap();
            assert_eq!(&decoded, col);

            let blob_digest = store.blobs().put(&bytes).unwrap();
            let mapped =
                MappedColumn::from_blob(store.blobs().get_mmap(&blob_digest).unwrap()).unwrap();
            assert_eq!(mapped.len(), col.len());
            assert_eq!(mapped.to_column_data().unwrap(), *col);

            // Verify mapped filter matches exact semantics (including > 2^53 int64 precision!).
            let active: RoaringBitmap = (0..3).collect();
            if *name == "i64" {
                let mask = mapped
                    .filter_mask(
                        &active,
                        &FilterExpr {
                            field: "i64".into(),
                            op: ComparisonOp::Eq,
                            value: ScalarValue::Int((1i64 << 54) + 1),
                        },
                        &FieldProjection::Identity,
                    )
                    .unwrap();
                assert_eq!(mask.iter().collect::<Vec<_>>(), vec![2]);
            }
            if *name == "text" {
                let mask = mapped
                    .filter_mask(
                        &active,
                        &FilterExpr {
                            field: "text".into(),
                            op: ComparisonOp::Eq,
                            value: ScalarValue::Text("en".into()),
                        },
                        &FieldProjection::Identity,
                    )
                    .unwrap();
                assert_eq!(mask.iter().collect::<Vec<_>>(), vec![0, 2]);
            }
            if *name == "f64" {
                let summary = mapped.summarize_numeric(&active);
                assert_eq!(summary.count, 2);
                assert_eq!(summary.nulls, 1);
                assert_eq!(summary.min, Some(0.25));
                assert_eq!(summary.max, Some(0.9));
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
