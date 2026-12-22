use std::fs;
use std::path::{Path, PathBuf};

use crate::ENGINE_VERSION;
use crate::error::{CoreError, Result};

/// Embedded local storage and execution handle for the Rust core.
#[derive(Debug)]
pub struct Engine {
    storage_root: PathBuf,
    read_only: bool,
}

impl Engine {
    /// Open or initialize a local storage root.
    pub fn open(storage_root: impl Into<PathBuf>, read_only: bool) -> Result<Self> {
        let storage_root = storage_root.into();
        if storage_root.as_os_str().is_empty() {
            return Err(CoreError::InvalidArgument(
                "storage path must not be empty".to_string(),
            ));
        }
        if read_only {
            if !storage_root.exists() {
                return Err(CoreError::NotFound(format!(
                    "storage directory does not exist: {}",
                    storage_root.display()
                )));
            }
            if !storage_root.is_dir() {
                return Err(CoreError::InvalidArgument(format!(
                    "storage path is not a directory: {}",
                    storage_root.display()
                )));
            }
        } else {
            fs::create_dir_all(&storage_root)?;
        }
        Ok(Self {
            storage_root,
            read_only,
        })
    }

    pub fn storage_root(&self) -> &Path {
        &self.storage_root
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn engine_version(&self) -> &'static str {
        ENGINE_VERSION
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_writable_creates_directory_and_reopens_read_only() {
        let base = std::env::temp_dir().join(format!("premixdb-core-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let storage = base.join("store");

        assert!(Engine::open(&storage, true).is_err());

        let writable = Engine::open(&storage, false).unwrap();
        assert_eq!(writable.storage_root(), storage.as_path());
        assert!(!writable.is_read_only());
        assert_eq!(writable.engine_version(), ENGINE_VERSION);

        let ro = Engine::open(&storage, true).unwrap();
        assert!(ro.is_read_only());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn rejects_empty_path() {
        assert!(Engine::open("", false).is_err());
    }
}
