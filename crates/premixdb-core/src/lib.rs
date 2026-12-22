//! Pure Rust core for premixdb storage, curation, mixing, and tokenization.

#![deny(unsafe_code)]

pub mod columns;
pub mod decontaminate;
pub mod dedupe;
pub mod engine;
pub mod error;
pub mod identity;
pub mod ir;
pub mod mix;
pub mod reader;
pub mod snapshot;
pub mod stats;
pub mod store;
pub mod tokenize;

pub use engine::{Engine, ProgressCallback, ProgressEvent, QuerySummary, StoredQuery};
pub use error::{CoreError, Result};
pub use identity::{CanonicalHasher, Digest, blake3_digest, blake3_hex};
pub use reader::{ShardReader, feistel_permutation};
pub use tokenize::{CoreTokenizer, TokenByteRange};

/// Explicit schema/execution version for the Rust core engine.
pub const ENGINE_VERSION: &str = "0.1.3-rust-v1";
