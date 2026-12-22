use crate::error::{CoreError, Result};

/// Fixed 32-byte BLAKE3 content/recipe digest.
pub type Digest = [u8; 32];

/// Compute the 32-byte BLAKE3 digest of arbitrary bytes.
pub fn blake3_digest(data: &[u8]) -> Digest {
    *blake3::hash(data).as_bytes()
}

/// Compute the lowercase hex-encoded 32-byte BLAKE3 digest of arbitrary bytes.
pub fn blake3_hex(data: &[u8]) -> String {
    blake3::hash(data).to_hex().to_string()
}

/// Encode a 32-byte digest as lowercase hexadecimal.
pub fn to_hex(digest: &Digest) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Decode a 64-character lowercase or uppercase hex string into a 32-byte digest.
pub fn from_hex(hex: &str) -> Result<Digest> {
    if hex.len() != 64 {
        return Err(CoreError::InvalidArgument(format!(
            "expected 64-character hex digest, got {} bytes",
            hex.len()
        )));
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in hex.as_bytes().chunks_exact(2).enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[idx] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(byte: u8) -> Result<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(CoreError::InvalidArgument(
            "invalid hexadecimal character in digest".to_string(),
        )),
    }
}

/// Domain-separated, length-prefixed canonical BLAKE3 hasher for deterministic IDs.
pub struct CanonicalHasher {
    inner: blake3::Hasher,
}

impl CanonicalHasher {
    /// Start a new canonical hash scoped to `domain`.
    pub fn new(domain: &str) -> Self {
        let mut inner = blake3::Hasher::new();
        inner.update(b"premixdb/");
        inner.update(domain.as_bytes());
        inner.update(b"\0");
        Self { inner }
    }

    pub fn fixed(&mut self, bytes: &[u8]) -> &mut Self {
        self.inner.update(bytes);
        self
    }

    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.u64(bytes.len() as u64);
        self.inner.update(bytes);
        self
    }

    pub fn str(&mut self, value: &str) -> &mut Self {
        self.bytes(value.as_bytes())
    }

    pub fn u64(&mut self, value: u64) -> &mut Self {
        self.inner.update(&value.to_le_bytes());
        self
    }

    pub fn i64(&mut self, value: i64) -> &mut Self {
        self.inner.update(&value.to_le_bytes());
        self
    }

    pub fn f64(&mut self, value: f64) -> &mut Self {
        // Normalize -0.0 to +0.0 so numerically equal floats produce identical digests.
        let bits = if value == 0.0 {
            0.0f64.to_bits()
        } else {
            value.to_bits()
        };
        self.u64(bits)
    }

    pub fn bool(&mut self, value: bool) -> &mut Self {
        self.inner.update(&[u8::from(value)]);
        self
    }

    pub fn finish(&self) -> Digest {
        *self.inner.finalize().as_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trip() {
        let digest = blake3_digest(b"premixdb");
        let hex = to_hex(&digest);
        assert_eq!(hex, blake3_hex(b"premixdb"));
        assert_eq!(from_hex(&hex).unwrap(), digest);
    }

    #[test]
    fn canonical_hasher_is_domain_separated_and_normalizes_signed_zero() {
        let mut a = CanonicalHasher::new("recipe");
        a.str("demo").f64(0.0);
        let mut b = CanonicalHasher::new("recipe");
        b.str("demo").f64(-0.0);
        assert_eq!(a.finish(), b.finish());

        let mut c = CanonicalHasher::new("other");
        c.str("demo").f64(0.0);
        assert_ne!(a.finish(), c.finish());
    }
}
