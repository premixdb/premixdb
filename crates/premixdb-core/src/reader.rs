//! Zero-copy mmap shard reader and exact 6-round BLAKE3 Feistel permutation.

use crate::error::{CoreError, Result};
use crate::store::{BlobStore, MappedBlob};

/// Six-round Feistel permutation with cycle walking; bit-identical to `premixdb.training.reader.permutation`.
pub fn feistel_permutation(index: u64, count: u64, seed: u64) -> u64 {
    if count <= 1 {
        return index;
    }
    let bit_length = 64 - (count - 1).leading_zeros();
    let half = bit_length.div_ceil(2);
    let mask = if half == 64 {
        u64::MAX
    } else {
        (1u64 << half) - 1
    };

    let mut value = index;
    loop {
        let mut left = value >> half;
        let mut right = value & mask;
        for round in 0u8..6 {
            let mut key = [0u8; 17];
            key[..8].copy_from_slice(&seed.to_be_bytes());
            key[8] = round;
            key[9..17].copy_from_slice(&right.to_be_bytes());
            let hash = blake3::hash(&key);
            let f = u64::from_be_bytes(hash.as_bytes()[..8].try_into().unwrap()) & mask;
            let next_left = right;
            let next_right = left ^ f;
            left = next_left;
            right = next_right;
        }
        value = (left << half) | right;
        if value < count {
            return value;
        }
    }
}

/// Zero-copy mmap reader over packed `u32` token and `u8` attention/loss mask shards.
pub struct ShardReader {
    tokens: MappedBlob,
    attention: MappedBlob,
    loss: MappedBlob,
    sequence_length: usize,
    num_sequences: usize,
}

impl ShardReader {
    pub fn open(
        blobs: &BlobStore,
        tokens_blob: &str,
        attention_blob: &str,
        loss_blob: &str,
        sequence_length: usize,
        num_sequences: usize,
    ) -> Result<Self> {
        let tokens = blobs.get_mmap(tokens_blob)?;
        let attention = blobs.get_mmap(attention_blob)?;
        let loss = blobs.get_mmap(loss_blob)?;

        let expected_tokens = num_sequences * sequence_length * 4;
        let expected_masks = num_sequences * sequence_length;
        if tokens.len() != expected_tokens
            || attention.len() != expected_masks
            || loss.len() != expected_masks
        {
            return Err(CoreError::Integrity(format!(
                "shard byte lengths do not match {num_sequences} x {sequence_length}"
            )));
        }

        Ok(Self {
            tokens,
            attention,
            loss,
            sequence_length,
            num_sequences,
        })
    }

    pub fn sequence_length(&self) -> usize {
        self.sequence_length
    }

    pub fn num_sequences(&self) -> usize {
        self.num_sequences
    }

    /// Return the raw little-endian `u32` token bytes for sequence `ordinal`.
    pub fn sequence_token_bytes(&self, ordinal: usize) -> Result<&[u8]> {
        if ordinal >= self.num_sequences {
            return Err(CoreError::InvalidArgument(format!(
                "sequence ordinal {ordinal} out of bounds ({})",
                self.num_sequences
            )));
        }
        let stride = self.sequence_length * 4;
        let start = ordinal * stride;
        Ok(&self.tokens.as_bytes()[start..start + stride])
    }

    /// Return the raw `u8` attention mask bytes for sequence `ordinal`.
    pub fn sequence_attention_bytes(&self, ordinal: usize) -> Result<&[u8]> {
        if ordinal >= self.num_sequences {
            return Err(CoreError::InvalidArgument(format!(
                "sequence ordinal {ordinal} out of bounds ({})",
                self.num_sequences
            )));
        }
        let start = ordinal * self.sequence_length;
        Ok(&self.attention.as_bytes()[start..start + self.sequence_length])
    }

    /// Return the raw `u8` loss mask bytes for sequence `ordinal`.
    pub fn sequence_loss_bytes(&self, ordinal: usize) -> Result<&[u8]> {
        if ordinal >= self.num_sequences {
            return Err(CoreError::InvalidArgument(format!(
                "sequence ordinal {ordinal} out of bounds ({})",
                self.num_sequences
            )));
        }
        let start = ordinal * self.sequence_length;
        Ok(&self.loss.as_bytes()[start..start + self.sequence_length])
    }

    /// Return the entire contiguous little-endian `u32` token buffer for a sequence window `[start, stop)`.
    pub fn window_token_bytes(&self, start: usize, stop: usize) -> Result<&[u8]> {
        if start > stop || stop > self.num_sequences {
            return Err(CoreError::InvalidArgument(
                "sequence window out of bounds".to_string(),
            ));
        }
        let stride = self.sequence_length * 4;
        Ok(&self.tokens.as_bytes()[start * stride..stop * stride])
    }

    /// Return the entire contiguous `u8` attention mask buffer for a sequence window `[start, stop)`.
    pub fn window_attention_bytes(&self, start: usize, stop: usize) -> Result<&[u8]> {
        if start > stop || stop > self.num_sequences {
            return Err(CoreError::InvalidArgument(
                "sequence window out of bounds".to_string(),
            ));
        }
        let stride = self.sequence_length;
        Ok(&self.attention.as_bytes()[start * stride..stop * stride])
    }

    /// Return the entire contiguous `u8` loss mask buffer for a sequence window `[start, stop)`.
    pub fn window_loss_bytes(&self, start: usize, stop: usize) -> Result<&[u8]> {
        if start > stop || stop > self.num_sequences {
            return Err(CoreError::InvalidArgument(
                "sequence window out of bounds".to_string(),
            ));
        }
        let stride = self.sequence_length;
        Ok(&self.loss.as_bytes()[start * stride..stop * stride])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn feistel_permutation_is_bijection() {
        let count = 37u64;
        let seen: HashSet<u64> = (0..count)
            .map(|i| feistel_permutation(i, count, 42))
            .collect();
        assert_eq!(seen.len(), count as usize);
        assert!(seen.iter().all(|&v| v < count));
        // Deterministic across calls
        assert_eq!(
            feistel_permutation(5, count, 42),
            feistel_permutation(5, count, 42)
        );
    }
}
