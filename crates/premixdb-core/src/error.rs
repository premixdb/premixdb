use std::io;

use thiserror::Error;

/// Structured errors produced by the Rust core engine.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("{0}")]
    InvalidArgument(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("read-only storage: {0}")]
    ReadOnly(String),

    #[error("integrity check failed: {0}")]
    Integrity(String),

    #[error("storage I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("catalog database error: {0}")]
    Database(#[from] rusqlite::Error),

    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}

pub type Result<T> = std::result::Result<T, CoreError>;
