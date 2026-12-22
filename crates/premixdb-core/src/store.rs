//! Typed SQLite catalog + content-addressed memory-mapped blob store.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use ahash::AHashMap;
use memmap2::Mmap;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::identity::{blake3_hex, from_hex};

const CATALOG_FILENAME: &str = "catalog.sqlite3";
const BLOBS_DIRNAME: &str = "blobs";

/// Read-only view over a content-addressed blob (mmap'd for non-empty files).
pub enum MappedBlob {
    Empty,
    Mapped(Mmap),
}

impl MappedBlob {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Mapped(mmap) => mmap.as_ref(),
        }
    }

    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn file_stamp(meta: &fs::Metadata) -> (u64, u128) {
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    (meta.len(), mtime)
}

/// Content-addressed blob store backed by atomic writes and read-only mmap views.
#[derive(Debug, Clone)]
pub struct BlobStore {
    root: PathBuf,
    read_only: bool,
    verified: Arc<Mutex<AHashMap<String, (u64, u128)>>>,
}

impl BlobStore {
    pub fn open(storage_root: &Path, read_only: bool) -> Result<Self> {
        let root = storage_root.join(BLOBS_DIRNAME);
        if !read_only {
            fs::create_dir_all(&root)?;
        }
        Ok(Self {
            root,
            read_only,
            verified: Arc::new(Mutex::new(AHashMap::new())),
        })
    }

    fn blob_path(&self, digest_hex: &str) -> Result<PathBuf> {
        let _ = from_hex(digest_hex)?;
        let prefix = &digest_hex[..2];
        Ok(self.root.join(prefix).join(format!("{digest_hex}.bin")))
    }

    /// Persist `data` under its BLAKE3 hex digest using atomic write-and-rename.
    pub fn put(&self, data: &[u8]) -> Result<String> {
        if self.read_only {
            return Err(CoreError::ReadOnly(
                "cannot write blobs in read-only mode".to_string(),
            ));
        }
        let digest_hex = blake3_hex(data);
        let path = self.blob_path(&digest_hex)?;
        if path.exists() {
            return Ok(digest_hex);
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_name = format!(
            ".{digest_hex}.{}.{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let tmp_path = path.with_file_name(tmp_name);
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(data)?;
            file.sync_all()?;
        }
        match fs::rename(&tmp_path, &path) {
            Ok(()) => {
                if let Ok(meta) = fs::metadata(&path)
                    && let Ok(mut guard) = self.verified.lock()
                {
                    guard.insert(digest_hex.clone(), file_stamp(&meta));
                }
                Ok(digest_hex)
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                if path.exists() {
                    Ok(digest_hex)
                } else {
                    Err(CoreError::Io(err))
                }
            }
        }
    }

    /// Memory-map a blob read-only and verify its BLAKE3 integrity digest.
    #[allow(unsafe_code)]
    pub fn get_mmap(&self, digest_hex: &str) -> Result<MappedBlob> {
        let path = self.blob_path(digest_hex)?;
        if !path.exists() {
            return Err(CoreError::NotFound(format!("missing blob {digest_hex}")));
        }
        let file = File::open(&path)?;
        let meta = file.metadata()?;
        let len = meta.len();
        let stamp = file_stamp(&meta);
        let blob = if len == 0 {
            MappedBlob::Empty
        } else {
            // SAFETY: Content-addressed blobs are written atomically via temp file + rename
            // and never mutated in place.
            let mmap = unsafe { Mmap::map(&file)? };
            MappedBlob::Mapped(mmap)
        };
        let already_verified = self
            .verified
            .lock()
            .ok()
            .and_then(|g| g.get(digest_hex).copied())
            == Some(stamp);
        if !already_verified {
            let actual = blake3_hex(blob.as_bytes());
            if actual != digest_hex {
                return Err(CoreError::Integrity(format!(
                    "blob {digest_hex} failed BLAKE3 verification (got {actual})"
                )));
            }
            if let Ok(mut guard) = self.verified.lock() {
                guard.insert(digest_hex.to_string(), stamp);
            }
        }
        Ok(blob)
    }

    /// Read a blob into an owned `Vec<u8>` with BLAKE3 verification.
    pub fn get_bytes(&self, digest_hex: &str) -> Result<Vec<u8>> {
        Ok(self.get_mmap(digest_hex)?.as_bytes().to_vec())
    }
}

/// Catalog metadata record for a corpus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusRecord {
    pub corpus_id: String,
    pub name: String,
    pub latest_snapshot_id: Option<String>,
}

/// Catalog metadata record for a snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotRecord {
    pub snapshot_id: String,
    pub corpus_id: String,
    pub base_snapshot_id: Option<String>,
    pub doc_count: u64,
    pub total_bytes: u64,
    pub total_chars: u64,
    pub text_blob: String,
    pub offsets_blob: String,
    pub meta_blob: String,
}

/// Catalog metadata record for an enrichment column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnRecord {
    pub snapshot_id: String,
    pub field_name: String,
    pub col_type: String,
    pub data_blob: String,
    pub meta_json: String,
}

/// Catalog metadata record for a materialized dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetRecord {
    pub dataset_id: String,
    pub spec_json: String,
    pub meta_json: String,
    pub tokens_blob: String,
    pub attention_blob: String,
    pub loss_blob: String,
    pub spans_blob: String,
}

/// Unified Rust-owned local storage: one typed `rusqlite` catalog + mmap blob store.
pub struct Store {
    root: PathBuf,
    read_only: bool,
    conn: Mutex<Connection>,
    blobs: BlobStore,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Store")
            .field("root", &self.root)
            .field("read_only", &self.read_only)
            .finish()
    }
}

impl Store {
    pub fn open(storage_root: impl Into<PathBuf>, read_only: bool) -> Result<Self> {
        let root = storage_root.into();
        if root.as_os_str().is_empty() {
            return Err(CoreError::InvalidArgument(
                "storage path must not be empty".to_string(),
            ));
        }
        let catalog_path = root.join(CATALOG_FILENAME);
        if read_only {
            if !root.exists() {
                return Err(CoreError::NotFound(format!(
                    "storage directory does not exist: {}",
                    root.display()
                )));
            }
            if !root.is_dir() {
                return Err(CoreError::InvalidArgument(format!(
                    "storage path is not a directory: {}",
                    root.display()
                )));
            }
            let conn = if catalog_path.exists() {
                Connection::open_with_flags(&catalog_path, OpenFlags::SQLITE_OPEN_READ_ONLY)?
            } else {
                // Allow opening an empty existing directory read-only with an in-memory empty schema.
                let c = Connection::open_in_memory()?;
                init_schema(&c)?;
                c
            };
            let blobs = BlobStore::open(&root, true)?;
            return Ok(Self {
                root,
                read_only,
                conn: Mutex::new(conn),
                blobs,
            });
        }

        fs::create_dir_all(&root)?;
        let conn = Connection::open(&catalog_path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        init_schema(&conn)?;
        let blobs = BlobStore::open(&root, false)?;
        Ok(Self {
            root,
            read_only,
            conn: Mutex::new(conn),
            blobs,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn blobs(&self) -> &BlobStore {
        &self.blobs
    }

    fn require_writable(&self, action: &str) -> Result<()> {
        if self.read_only {
            return Err(CoreError::ReadOnly(format!(
                "cannot {action} in a read-only session"
            )));
        }
        Ok(())
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| CoreError::Integrity("catalog mutex poisoned".to_string()))
    }

    // ---- Corpora ----

    pub fn upsert_corpus(
        &self,
        corpus_id: &str,
        name: &str,
        latest_snapshot_id: Option<&str>,
    ) -> Result<()> {
        self.require_writable("register corpus")?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO corpora (corpus_id, name, latest_snapshot_id) VALUES (?1, ?2, ?3)
             ON CONFLICT(corpus_id) DO UPDATE SET
               name = excluded.name,
               latest_snapshot_id = COALESCE(excluded.latest_snapshot_id, corpora.latest_snapshot_id)",
            params![corpus_id, name, latest_snapshot_id],
        )?;
        Ok(())
    }

    pub fn get_corpus_by_name(&self, name: &str) -> Result<Option<CorpusRecord>> {
        let conn = self.lock_conn()?;
        let row = conn
            .query_row(
                "SELECT corpus_id, name, latest_snapshot_id FROM corpora WHERE name = ?1",
                params![name],
                |row| {
                    Ok(CorpusRecord {
                        corpus_id: row.get(0)?,
                        name: row.get(1)?,
                        latest_snapshot_id: row.get(2)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn list_corpora(&self) -> Result<Vec<CorpusRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare("SELECT corpus_id, name, latest_snapshot_id FROM corpora ORDER BY name ASC")?;
        let rows = stmt
            .query_map([], |row| {
                Ok(CorpusRecord {
                    corpus_id: row.get(0)?,
                    name: row.get(1)?,
                    latest_snapshot_id: row.get(2)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    // ---- Snapshots ----

    pub fn put_snapshot(&self, rec: &SnapshotRecord) -> Result<()> {
        self.require_writable("save snapshot")?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR IGNORE INTO snapshots (
                snapshot_id, corpus_id, base_snapshot_id,
                doc_count, total_bytes, total_chars,
                text_blob, offsets_blob, meta_blob
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                rec.snapshot_id,
                rec.corpus_id,
                rec.base_snapshot_id,
                rec.doc_count as i64,
                rec.total_bytes as i64,
                rec.total_chars as i64,
                rec.text_blob,
                rec.offsets_blob,
                rec.meta_blob,
            ],
        )?;
        Ok(())
    }

    pub fn get_snapshot(&self, snapshot_id: &str) -> Result<Option<SnapshotRecord>> {
        let conn = self.lock_conn()?;
        let row = conn
            .query_row(
                "SELECT snapshot_id, corpus_id, base_snapshot_id, doc_count, total_bytes, total_chars,
                        text_blob, offsets_blob, meta_blob
                 FROM snapshots WHERE snapshot_id = ?1",
                params![snapshot_id],
                |row| {
                    Ok(SnapshotRecord {
                        snapshot_id: row.get(0)?,
                        corpus_id: row.get(1)?,
                        base_snapshot_id: row.get(2)?,
                        doc_count: row.get::<_, i64>(3)? as u64,
                        total_bytes: row.get::<_, i64>(4)? as u64,
                        total_chars: row.get::<_, i64>(5)? as u64,
                        text_blob: row.get(6)?,
                        offsets_blob: row.get(7)?,
                        meta_blob: row.get(8)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    // ---- Columns ----

    pub fn put_column(&self, rec: &ColumnRecord) -> Result<()> {
        self.require_writable("save column")?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR REPLACE INTO columns (snapshot_id, field_name, col_type, data_blob, meta_json)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                rec.snapshot_id,
                rec.field_name,
                rec.col_type,
                rec.data_blob,
                rec.meta_json
            ],
        )?;
        Ok(())
    }

    pub fn get_column(&self, snapshot_id: &str, field_name: &str) -> Result<Option<ColumnRecord>> {
        let conn = self.lock_conn()?;
        let row = conn
            .query_row(
                "SELECT snapshot_id, field_name, col_type, data_blob, meta_json
                 FROM columns WHERE snapshot_id = ?1 AND field_name = ?2",
                params![snapshot_id, field_name],
                |row| {
                    Ok(ColumnRecord {
                        snapshot_id: row.get(0)?,
                        field_name: row.get(1)?,
                        col_type: row.get(2)?,
                        data_blob: row.get(3)?,
                        meta_json: row.get(4)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn list_columns(&self, snapshot_id: &str) -> Result<Vec<ColumnRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT snapshot_id, field_name, col_type, data_blob, meta_json
             FROM columns WHERE snapshot_id = ?1 ORDER BY field_name ASC",
        )?;
        let rows = stmt
            .query_map(params![snapshot_id], |row| {
                Ok(ColumnRecord {
                    snapshot_id: row.get(0)?,
                    field_name: row.get(1)?,
                    col_type: row.get(2)?,
                    data_blob: row.get(3)?,
                    meta_json: row.get(4)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    // ---- Queries ----

    pub fn put_query(&self, query_id: &str, plan_json: &str, result_blob: &str) -> Result<()> {
        self.require_writable("save query")?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR IGNORE INTO queries (query_id, plan_json, result_blob) VALUES (?1, ?2, ?3)",
            params![query_id, plan_json, result_blob],
        )?;
        Ok(())
    }

    pub fn get_query(&self, query_id: &str) -> Result<Option<(String, String)>> {
        let conn = self.lock_conn()?;
        let row = conn
            .query_row(
                "SELECT plan_json, result_blob FROM queries WHERE query_id = ?1",
                params![query_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        Ok(row)
    }

    // ---- Mixtures ----

    pub fn put_mixture(&self, mix_id: &str, spec_json: &str, resolved_json: &str) -> Result<()> {
        self.require_writable("save mixture")?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR REPLACE INTO mixtures (mix_id, spec_json, resolved_json) VALUES (?1, ?2, ?3)",
            params![mix_id, spec_json, resolved_json],
        )?;
        Ok(())
    }

    pub fn get_mixture(&self, mix_id: &str) -> Result<Option<(String, String)>> {
        let conn = self.lock_conn()?;
        let row = conn
            .query_row(
                "SELECT spec_json, resolved_json FROM mixtures WHERE mix_id = ?1",
                params![mix_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        Ok(row)
    }

    // ---- Datasets ----

    pub fn put_dataset(&self, rec: &DatasetRecord) -> Result<()> {
        self.require_writable("save dataset")?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR REPLACE INTO datasets (
                dataset_id, spec_json, meta_json,
                tokens_blob, attention_blob, loss_blob, spans_blob
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                rec.dataset_id,
                rec.spec_json,
                rec.meta_json,
                rec.tokens_blob,
                rec.attention_blob,
                rec.loss_blob,
                rec.spans_blob,
            ],
        )?;
        Ok(())
    }

    pub fn get_dataset(&self, dataset_id: &str) -> Result<Option<DatasetRecord>> {
        let conn = self.lock_conn()?;
        let row = conn
            .query_row(
                "SELECT dataset_id, spec_json, meta_json, tokens_blob, attention_blob, loss_blob, spans_blob
                 FROM datasets WHERE dataset_id = ?1",
                params![dataset_id],
                |row| {
                    Ok(DatasetRecord {
                        dataset_id: row.get(0)?,
                        spec_json: row.get(1)?,
                        meta_json: row.get(2)?,
                        tokens_blob: row.get(3)?,
                        attention_blob: row.get(4)?,
                        loss_blob: row.get(5)?,
                        spans_blob: row.get(6)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    // ---- Document-level Enrichment Cache ----

    pub fn get_cached_enrichment(
        &self,
        content_hash: &str,
        field_name: &str,
        provider_digest: &str,
    ) -> Result<Option<String>> {
        let conn = self.lock_conn()?;
        let row = conn
            .query_row(
                "SELECT value_json FROM enrichment_cache
                 WHERE content_hash = ?1 AND field_name = ?2 AND provider_digest = ?3",
                params![content_hash, field_name, provider_digest],
                |row| row.get(0),
            )
            .optional()?;
        Ok(row)
    }

    pub fn put_cached_enrichments(&self, rows: &[(String, String, String, String)]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        self.require_writable("cache enrichment values")?;
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO enrichment_cache
                 (content_hash, field_name, provider_digest, value_json)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            for (content_hash, field_name, provider_digest, value_json) in rows {
                stmt.execute(params![
                    content_hash,
                    field_name,
                    provider_digest,
                    value_json
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS corpora (
            corpus_id TEXT PRIMARY KEY,
            name TEXT UNIQUE NOT NULL,
            latest_snapshot_id TEXT
        );
        CREATE TABLE IF NOT EXISTS snapshots (
            snapshot_id TEXT PRIMARY KEY,
            corpus_id TEXT NOT NULL,
            base_snapshot_id TEXT,
            doc_count INTEGER NOT NULL,
            total_bytes INTEGER NOT NULL,
            total_chars INTEGER NOT NULL,
            text_blob TEXT NOT NULL,
            offsets_blob TEXT NOT NULL,
            meta_blob TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS columns (
            snapshot_id TEXT NOT NULL,
            field_name TEXT NOT NULL,
            col_type TEXT NOT NULL,
            data_blob TEXT NOT NULL,
            meta_json TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, field_name)
        );
        CREATE TABLE IF NOT EXISTS queries (
            query_id TEXT PRIMARY KEY,
            plan_json TEXT NOT NULL,
            result_blob TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS mixtures (
            mix_id TEXT PRIMARY KEY,
            spec_json TEXT NOT NULL,
            resolved_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_id TEXT PRIMARY KEY,
            spec_json TEXT NOT NULL,
            meta_json TEXT NOT NULL,
            tokens_blob TEXT NOT NULL,
            attention_blob TEXT NOT NULL,
            loss_blob TEXT NOT NULL,
            spans_blob TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS enrichment_cache (
            content_hash TEXT NOT NULL,
            field_name TEXT NOT NULL,
            provider_digest TEXT NOT NULL,
            value_json TEXT NOT NULL,
            PRIMARY KEY(content_hash, field_name, provider_digest)
        );",
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "premixdb-store-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn blob_put_get_and_integrity_check() {
        let dir = temp_dir("blob");
        let store = Store::open(&dir, false).unwrap();
        let digest = store.blobs().put(b"hello premixdb").unwrap();
        let mapped = store.blobs().get_mmap(&digest).unwrap();
        assert_eq!(mapped.as_bytes(), b"hello premixdb");

        // Empty blob also works cleanly without mmap'ing zero bytes.
        let empty = store.blobs().put(b"").unwrap();
        assert_eq!(store.blobs().get_mmap(&empty).unwrap().as_bytes(), b"");

        // Corrupting the file on disk is detected.
        let path = dir
            .join("blobs")
            .join(&digest[..2])
            .join(format!("{digest}.bin"));
        fs::write(&path, b"corrupted data").unwrap();
        assert!(matches!(
            store.blobs().get_mmap(&digest),
            Err(CoreError::Integrity(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn catalog_persists_across_reopen_and_enforces_read_only() {
        let dir = temp_dir("catalog");
        {
            let store = Store::open(&dir, false).unwrap();
            store.upsert_corpus("c1", "demo", Some("s1")).unwrap();
            assert_eq!(store.list_corpora().unwrap().len(), 1);
        }
        let ro = Store::open(&dir, true).unwrap();
        let corpus = ro.get_corpus_by_name("demo").unwrap().unwrap();
        assert_eq!(corpus.corpus_id, "c1");
        assert_eq!(corpus.latest_snapshot_id.as_deref(), Some("s1"));
        assert!(matches!(
            ro.upsert_corpus("c2", "other", None),
            Err(CoreError::ReadOnly(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
