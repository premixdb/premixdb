//! Pure Rust core for premixdb storage, curation, mixing, and tokenization.

#![forbid(unsafe_code)]

pub mod engine;
pub mod error;
pub mod identity;
pub mod ir;

pub use engine::Engine;
pub use error::{CoreError, Result};
pub use identity::{CanonicalHasher, Digest, blake3_digest, blake3_hex};

/// Explicit schema/execution version for the Rust core engine.
pub const ENGINE_VERSION: &str = "0.1.3-rust-v1";
