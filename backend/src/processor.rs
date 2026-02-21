use crate::ann::AnnIndex;
use crate::config::IncrementalConfig;
use crate::document::{FileEntry, FileStatus};
use crate::embedding::EmbeddingManager;
use crate::indexer::TantivyIndexer;
use crate::metadata::MetadataDb;
use crate::parser::ParserRegistry;
use crate::vector_store::VectorStore;
use crate::work_queue::{parse_event_row, FileEventType};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use uuid::Uuid;

/// Errors produced by the incremental processor.
#[derive(Debug, thiserror::Error)]
pub enum ProcessorError {
    #[error("Tantivy error: {0}")]
    Tantivy(#[from] tantivy::TantivyError),
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Parse error: {0}")]
    Parse(String),
    #[error("Embedding error: {0}")]
    Embed(String),
}

/// Drives incremental file indexing from the persistent SQLite event queue.
///
/// Runs on a dedicated thread. Polls `file_events` FIFO, processes each event
/// according to the crash-safe ordering documented in the Phase 4 spec.
pub struct IncrementalProcessor {
    pub db: Arc<Mutex<MetadataDb>>,
    pub indexer: Arc<TantivyIndexer>,
    pub vector_store: Arc<Mutex<VectorStore>>,
    pub ann: Arc<RwLock<AnnIndex>>,
    pub embedder: Option<Arc<EmbeddingManager>>,
    pub parser_registry: Arc<ParserRegistry>,
    pub config: IncrementalConfig,
    /// Memory budget for the Tantivy writer (bytes).
    pub writer_budget: usize,
}

impl IncrementalProcessor {
    /// Start the processor loop. Blocks until `shutdown` is set.
    pub fn run(self, shutdown: Arc<AtomicBool>) {
        log::info!("IncrementalProcessor started");
        let poll_dur = Duration::from_millis(self.config.polling_interval_ms);

        // On startup: re-enqueue any previously interrupted indexing operations
        {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            match db.reenqueue_interrupted_indexing() {
                Ok(n) if n > 0 => log::info!("Crash recovery: re-enqueued {} interrupted files", n),
                Ok(_) => {}
                Err(e) => log::error!("Crash recovery scan failed: {}", e),
            }
        }

        loop {
            if shutdown.load(Ordering::Relaxed) {
                break;
            }

            let next = {
                let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
                db.dequeue_next_event()
            };

            match next {
                Err(e) => {
                    log::error!("Queue poll error: {}", e);
                    std::thread::sleep(poll_dur);
                }
                Ok(None) => {
                    // Queue empty — wait before polling again
                    std::thread::sleep(poll_dur);
                }
                Ok(Some((id, path, event_type, rename_to))) => {
                    let Some(event) = parse_event_row(id, path, event_type, rename_to) else {
                        // Unknown event type — remove and skip
                        let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
                        let _ = db.delete_event(id);
                        continue;
                    };

                    log::debug!("Processing event: {:?} {:?}", event.event_type, event.path);

                    let result = match &event.event_type {
                        FileEventType::Create => self.handle_create(&event.path),
                        FileEventType::Modify => self.handle_modify(&event.path),
                        FileEventType::Delete => self.handle_delete(&event.path),
                        FileEventType::Rename { to } => self.handle_rename(&event.path, to),
                    };

                    match result {
                        Ok(()) => {
                            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
                            let _ = db.delete_event(id);
                        }
                        Err(e) => {
                            log::error!("Event processing failed for {:?}: {}", event.path, e);
                            // Leave event in queue — it will retry on next poll
                            std::thread::sleep(poll_dur);
                        }
                    }

                    // After each processed event, check if ANN needs rebuild
                    self.maybe_rebuild_ann();
                }
            }
        }

        log::info!("IncrementalProcessor stopped");
    }

    // ── Create ───────────────────────────────────────────────────────────────

    fn handle_create(&self, path: &PathBuf) -> Result<(), ProcessorError> {
        if !path.exists() {
            log::debug!(
                "Create event for non-existent file, skipping: {}",
                path.display()
            );
            return Ok(());
        }

        let entry = file_entry(path)?;
        let doc = self
            .parser_registry
            .parse_entry(&entry)
            .map_err(|e| ProcessorError::Parse(e.to_string()))?;

        let doc_id = doc.id.to_string();
        let content_hash = blake3_path(path)?;

        // 1. Register in metadata DB
        {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            db.upsert(&path.to_string_lossy(), &doc_id, FileStatus::Indexing)?;
        }

        // 2. Add to Tantivy
        let mut writer = self.indexer.writer(self.writer_budget)?;
        self.indexer.add_document(&writer, &doc, 8 * 1024)?;
        writer.commit()?;

        // 3. Embed + insert into ANN (embed first, no lock)
        if let Some(ref embedder) = self.embedder {
            match embedder.embed_query(&doc.content) {
                Ok(vec) => {
                    let vector_id = {
                        let mut vs = self.vector_store.lock().unwrap_or_else(|p| p.into_inner());
                        vs.append(&vec)
                            .map_err(|e| ProcessorError::Io(std::io::Error::other(e.to_string())))?
                    };

                    // Lock ANN only during insert (never during embedding)
                    {
                        let mut ann = self.ann.write().unwrap_or_else(|p| p.into_inner());
                        ann.insert(vector_id, &vec)
                            .map_err(|e| ProcessorError::Embed(e.to_string()))?;
                    }

                    let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
                    db.set_vector_id(&doc_id, vector_id)?;
                }
                Err(e) => {
                    log::warn!("Embedding failed for {:?}, lexical-only: {}", path, e);
                }
            }
        }

        // 4. Finalize
        {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            db.set_content_hash(&path.to_string_lossy(), &content_hash)?;
            db.mark_indexed(&path.to_string_lossy())?;
        }

        log::info!("Indexed (create): {}", path.display());
        Ok(())
    }

    // ── Modify ───────────────────────────────────────────────────────────────

    fn handle_modify(&self, path: &PathBuf) -> Result<(), ProcessorError> {
        if !path.exists() {
            // File was deleted between event and processing — treat as delete
            return self.handle_delete(path);
        }

        // No-op detection: hash unchanged → skip everything
        let new_hash = blake3_path(path)?;
        let path_str = path.to_string_lossy().to_string();
        let old_hash = {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            db.get_content_hash(&path_str)?
        };
        if old_hash.as_deref() == Some(&new_hash) {
            log::debug!("No-op modify (hash unchanged): {}", path.display());
            return Ok(());
        }

        // Fetch old doc_id and vector_id before we start modifying
        let (old_doc_id, old_vector_id) = {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            let doc_id = db.get_doc_id(&path_str)?;
            let vid = if let Some(ref did) = doc_id {
                db.get_vector_id(did)?
            } else {
                None
            };
            (doc_id, vid)
        };

        let entry = file_entry(path)?;
        let new_doc = self
            .parser_registry
            .parse_entry(&entry)
            .map_err(|e| ProcessorError::Parse(e.to_string()))?;

        let new_doc_id = new_doc.id.to_string();

        // Mark as indexing (crash recovery anchor)
        {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            db.upsert(&path_str, &new_doc_id, FileStatus::Indexing)?;
        }

        // 1. Add new Tantivy doc
        let mut writer = self.indexer.writer(self.writer_budget)?;
        self.indexer.add_document(&writer, &new_doc, 8 * 1024)?;
        writer.commit()?;

        // 2. Embed (no ANN lock)
        let new_vector_id: Option<u64> = if let Some(ref embedder) = self.embedder {
            match embedder.embed_query(&new_doc.content) {
                Ok(vec) => {
                    let vid = {
                        let mut vs = self.vector_store.lock().unwrap_or_else(|p| p.into_inner());
                        vs.append(&vec)
                            .map_err(|e| ProcessorError::Io(std::io::Error::other(e.to_string())))?
                    };

                    // 3. Lock ANN: insert new + tombstone old in single write window
                    {
                        let mut ann = self.ann.write().unwrap_or_else(|p| p.into_inner());
                        ann.insert(vid, &vec)
                            .map_err(|e| ProcessorError::Embed(e.to_string()))?;
                        if let Some(old_vid) = old_vector_id {
                            ann.tombstone(old_vid);
                        }
                    }

                    Some(vid)
                }
                Err(e) => {
                    log::warn!("Re-embedding failed for {:?}: {}", path, e);
                    None
                }
            }
        } else {
            None
        };

        // 4. Update vector_map and content_hash
        {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(vid) = new_vector_id {
                db.set_vector_id(&new_doc_id, vid)?;
            }
            if let Some(ref old_did) = old_doc_id {
                if old_did != &new_doc_id {
                    db.remove_vector_id(old_did)?;
                }
            }
            db.set_content_hash(&path_str, &new_hash)?;
        }

        // 5. Delete old Tantivy doc
        if let Some(ref old_did) = old_doc_id {
            if old_did != &new_doc_id {
                let mut writer2 = self.indexer.writer(self.writer_budget)?;
                self.indexer.delete_by_doc_id(&writer2, old_did);
                writer2.commit()?;
            }
        }

        // 6. Mark indexed
        {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            db.mark_indexed(&path_str)?;
        }

        log::info!("Indexed (modify): {}", path.display());
        Ok(())
    }

    // ── Delete ───────────────────────────────────────────────────────────────

    fn handle_delete(&self, path: &PathBuf) -> Result<(), ProcessorError> {
        let path_str = path.to_string_lossy().to_string();

        let (doc_id, vector_id) = {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            let doc_id = db.get_doc_id(&path_str)?;
            let vid = if let Some(ref did) = doc_id {
                db.get_vector_id(did)?
            } else {
                None
            };
            (doc_id, vid)
        };

        // 1. Tombstone vector (before anything else)
        if let Some(vid) = vector_id {
            let mut ann = self.ann.write().unwrap_or_else(|p| p.into_inner());
            ann.tombstone(vid);
        }

        // 2. Delete from Tantivy
        if let Some(ref did) = doc_id {
            let mut writer = self.indexer.writer(self.writer_budget)?;
            self.indexer.delete_by_doc_id(&writer, did);
            writer.commit()?;
        }

        // 3. Clean up metadata
        {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ref did) = doc_id {
                db.remove_vector_id(did)?;
            }
            db.mark_tombstone(&path_str)?;
        }

        log::info!("Removed (delete): {}", path.display());
        Ok(())
    }

    // ── Rename ───────────────────────────────────────────────────────────────

    fn handle_rename(&self, from: &PathBuf, to: &PathBuf) -> Result<(), ProcessorError> {
        let from_str = from.to_string_lossy().to_string();
        let to_str = to.to_string_lossy().to_string();

        if !to.exists() {
            // Rename destination gone — treat as delete
            return self.handle_delete(from);
        }

        let (old_doc_id, old_vector_id) = {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            let doc_id = db.get_doc_id(&from_str)?;
            let vid = if let Some(ref did) = doc_id {
                db.get_vector_id(did)?
            } else {
                None
            };
            (doc_id, vid)
        };

        // If we don't know the old path, treat as a fresh create
        let Some(old_doc_id) = old_doc_id else {
            return self.handle_create(to);
        };

        // Preserve same doc_id — just update path. Re-use same Uuid.
        let doc_id = old_doc_id.clone();
        let uuid: Uuid = doc_id.parse().unwrap_or_else(|_| Uuid::new_v4());

        let entry = file_entry(to)?;
        let mut new_doc = self
            .parser_registry
            .parse_entry(&entry)
            .map_err(|e| ProcessorError::Parse(e.to_string()))?;
        new_doc.id = uuid; // preserve doc_id

        // 1. Delete old Tantivy doc
        let mut writer = self.indexer.writer(self.writer_budget)?;
        self.indexer.delete_by_doc_id(&writer, &old_doc_id);
        writer.commit()?;

        // 2. Re-add with preserved doc_id + new path
        let mut writer2 = self.indexer.writer(self.writer_budget)?;
        self.indexer.add_document(&writer2, &new_doc, 8 * 1024)?;
        writer2.commit()?;

        // 3. Update metadata — move doc_id to new path, vector_id unchanged
        {
            let db = self.db.lock().unwrap_or_else(|p| p.into_inner());
            db.upsert(&to_str, &doc_id, FileStatus::Indexed)?;
            db.mark_tombstone(&from_str)?;
            // Preserve vector mapping under same doc_id
            if let Some(vid) = old_vector_id {
                db.set_vector_id(&doc_id, vid)?;
            }
        }

        log::info!("Renamed: {} → {}", from.display(), to.display());
        Ok(())
    }

    // ── ANN Rebuild ──────────────────────────────────────────────────────────

    /// Check tombstone ratio and atomically rebuild ANN if over threshold.
    /// Builds new index outside the write lock, then swaps whole struct.
    fn maybe_rebuild_ann(&self) {
        let needs = {
            self.ann
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .needs_rebuild()
        };

        if !needs {
            return;
        }

        log::info!("ANN rebuild triggered");

        // Fetch all vectors from VectorStore (no ANN lock held)
        let all_vecs = {
            let mut vs = self.vector_store.lock().unwrap_or_else(|p| p.into_inner());
            match vs.iter_all() {
                Ok(v) => v,
                Err(e) => {
                    log::error!("ANN rebuild failed (iter_all): {}", e);
                    return;
                }
            }
        };

        // Build new AnnIndex outside write lock
        let ann_config = {
            let cfg = &self.config;
            crate::ann::AnnConfig {
                m: 16,
                ef_construction: 200,
                ef_search: 50,
                rebuild_threshold: cfg.rebuild_threshold,
            }
        };

        // Get the index directory from the current AnnIndex
        let index_dir = {
            self.ann
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .index_dir()
                .to_path_buf()
        };

        match crate::ann::AnnIndex::open(&index_dir, ann_config) {
            Ok(mut new_ann) => {
                // Populate new ann from all_vecs (outside lock, no search blocking)
                // We only insert non-tombstoned vectors (rebuild skips tombstones).
                // But new_ann doesn't know tombstones — we pass all_vecs to rebuild():
                if let Err(e) = new_ann.rebuild(all_vecs) {
                    log::error!("ANN rebuild failed: {}", e);
                    return;
                }

                // Atomic whole-struct swap
                let mut ann = self.ann.write().unwrap_or_else(|p| p.into_inner());
                *ann = new_ann;
                log::info!("ANN rebuild complete");
            }
            Err(e) => {
                log::error!("ANN rebuild open failed: {}", e);
            }
        }
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────

/// Build a FileEntry from the filesystem at the given path.
fn file_entry(path: &PathBuf) -> Result<FileEntry, ProcessorError> {
    let meta = std::fs::metadata(path)?;
    Ok(FileEntry {
        path: path.clone(),
        size: meta.len(),
        mtime: meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH),
    })
}

/// Compute blake3 hash of a file's full content.
pub fn blake3_path(path: &PathBuf) -> Result<String, ProcessorError> {
    let bytes = std::fs::read(path)?;
    let hash = blake3::hash(&bytes);
    Ok(hash.to_hex().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_blake3_deterministic() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        std::fs::write(&path, b"hello incremental").unwrap();

        let h1 = blake3_path(&path).unwrap();
        let h2 = blake3_path(&path).unwrap();
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_blake3_differs_on_content_change() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("f.txt");
        std::fs::write(&path, b"version 1").unwrap();
        let h1 = blake3_path(&path).unwrap();
        std::fs::write(&path, b"version 2").unwrap();
        let h2 = blake3_path(&path).unwrap();
        assert_ne!(h1, h2);
    }
}
