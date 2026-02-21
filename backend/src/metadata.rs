use crate::document::FileStatus;
use rusqlite::{params, Connection, Result as SqlResult};
use std::path::Path;

/// Minimal metadata DB — Tantivy is the source of truth for document metadata.
/// SQLite only tracks: path → doc_id, indexing status.
pub struct MetadataDb {
    conn: Connection,
}

impl MetadataDb {
    /// Open or create the metadata database at the given path.
    pub fn open(db_path: &Path) -> SqlResult<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA busy_timeout=5000;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS files (
                path         TEXT PRIMARY KEY,
                doc_id       TEXT NOT NULL,
                status       TEXT NOT NULL DEFAULT 'pending',
                content_hash TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_files_status ON files(status);

            CREATE TABLE IF NOT EXISTS vector_map (
                doc_id    TEXT PRIMARY KEY,
                vector_id INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS file_events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                path        TEXT NOT NULL UNIQUE,
                event_type  TEXT NOT NULL,
                rename_to   TEXT,
                created_at  INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_file_events_id ON file_events(id);",
        )?;
        Ok(Self { conn })
    }

    /// Open an in-memory database (for testing).
    pub fn open_in_memory() -> SqlResult<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute(
            "CREATE TABLE IF NOT EXISTS files (
                path    TEXT PRIMARY KEY,
                doc_id  TEXT NOT NULL,
                status  TEXT NOT NULL DEFAULT 'pending'
            )",
            [],
        )?;
        Ok(Self { conn })
    }

    /// Insert or update a file entry.
    pub fn upsert(&self, path: &str, doc_id: &str, status: FileStatus) -> SqlResult<()> {
        self.conn.execute(
            "INSERT INTO files (path, doc_id, status)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(path) DO UPDATE SET doc_id = ?2, status = ?3",
            params![path, doc_id, status.as_str()],
        )?;
        Ok(())
    }

    /// Mark a file as currently being indexed.
    pub fn mark_indexing(&self, path: &str) -> SqlResult<()> {
        self.conn.execute(
            "UPDATE files SET status = 'indexing' WHERE path = ?1",
            params![path],
        )?;
        Ok(())
    }

    /// Mark a file as indexed.
    pub fn mark_indexed(&self, path: &str) -> SqlResult<()> {
        self.conn.execute(
            "UPDATE files SET status = 'indexed' WHERE path = ?1",
            params![path],
        )?;
        Ok(())
    }

    /// Mark a file as tombstoned (deleted from filesystem).
    pub fn mark_tombstone(&self, path: &str) -> SqlResult<()> {
        self.conn.execute(
            "UPDATE files SET status = 'tombstone' WHERE path = ?1",
            params![path],
        )?;
        Ok(())
    }

    /// Get the doc_id for a given path.
    pub fn get_doc_id(&self, path: &str) -> SqlResult<Option<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT doc_id FROM files WHERE path = ?1")?;
        let mut rows = stmt.query(params![path])?;
        if let Some(row) = rows.next()? {
            Ok(Some(row.get(0)?))
        } else {
            Ok(None)
        }
    }

    /// Get the status for a given path.
    pub fn get_status(&self, path: &str) -> SqlResult<Option<FileStatus>> {
        let mut stmt = self
            .conn
            .prepare("SELECT status FROM files WHERE path = ?1")?;
        let mut rows = stmt.query(params![path])?;
        if let Some(row) = rows.next()? {
            let status_str: String = row.get(0)?;
            Ok(FileStatus::from_str(&status_str))
        } else {
            Ok(None)
        }
    }

    /// Count files by status.
    pub fn count_by_status(&self, status: FileStatus) -> SqlResult<u64> {
        let mut stmt = self
            .conn
            .prepare("SELECT COUNT(*) FROM files WHERE status = ?1")?;
        let count: u64 = stmt.query_row(params![status.as_str()], |row| row.get(0))?;
        Ok(count)
    }

    /// Total files tracked.
    pub fn total_count(&self) -> SqlResult<u64> {
        let count: u64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))?;
        Ok(count)
    }

    /// Get all files with a given status.
    pub fn get_by_status(&self, status: FileStatus) -> SqlResult<Vec<(String, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, doc_id FROM files WHERE status = ?1")?;
        let rows = stmt.query_map(params![status.as_str()], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// Remove a file entry entirely.
    pub fn remove(&self, path: &str) -> SqlResult<()> {
        self.conn
            .execute("DELETE FROM files WHERE path = ?1", params![path])?;
        Ok(())
    }

    /// Recover from crash: reset all 'indexing' entries back to 'pending'.
    pub fn recover_indexing_to_pending(&self) -> SqlResult<usize> {
        let changed = self.conn.execute(
            "UPDATE files SET status = 'pending' WHERE status = 'indexing'",
            [],
        )?;
        Ok(changed)
    }

    // ── Content hash (no-op detection) ──────────────────────────────

    /// Store a blake3 content hash for a file path.
    pub fn set_content_hash(&self, path: &str, hash: &str) -> SqlResult<()> {
        self.conn.execute(
            "UPDATE files SET content_hash = ?1 WHERE path = ?2",
            params![hash, path],
        )?;
        Ok(())
    }

    /// Retrieve stored content hash for a file path.
    pub fn get_content_hash(&self, path: &str) -> SqlResult<Option<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT content_hash FROM files WHERE path = ?1")?;
        let mut rows = stmt.query(params![path])?;
        if let Some(row) = rows.next()? {
            Ok(row.get(0)?)
        } else {
            Ok(None)
        }
    }

    // ── Vector map ──────────────────────────────────────────────────

    /// Map a doc_id to its vector_id in the ANN store.
    pub fn set_vector_id(&self, doc_id: &str, vector_id: u64) -> SqlResult<()> {
        self.conn.execute(
            "INSERT INTO vector_map (doc_id, vector_id)
             VALUES (?1, ?2)
             ON CONFLICT(doc_id) DO UPDATE SET vector_id = ?2",
            params![doc_id, vector_id as i64],
        )?;
        Ok(())
    }

    /// Look up the vector_id for a doc_id.
    pub fn get_vector_id(&self, doc_id: &str) -> SqlResult<Option<u64>> {
        let mut stmt = self
            .conn
            .prepare("SELECT vector_id FROM vector_map WHERE doc_id = ?1")?;
        let mut rows = stmt.query(params![doc_id])?;
        if let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            Ok(Some(id as u64))
        } else {
            Ok(None)
        }
    }

    /// Remove a vector_id mapping (on delete).
    pub fn remove_vector_id(&self, doc_id: &str) -> SqlResult<()> {
        self.conn
            .execute("DELETE FROM vector_map WHERE doc_id = ?1", params![doc_id])?;
        Ok(())
    }

    // ── File event queue ────────────────────────────────────────────

    /// Enqueue a file event (coalesced: replaces existing row for same path).
    pub fn enqueue_event(
        &self,
        path: &str,
        event_type: &str,
        rename_to: Option<&str>,
    ) -> SqlResult<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        // Coalesce: delete existing row for path, then insert fresh
        self.conn
            .execute("DELETE FROM file_events WHERE path = ?1", params![path])?;
        self.conn.execute(
            "INSERT INTO file_events (path, event_type, rename_to, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![path, event_type, rename_to, now],
        )?;
        Ok(())
    }

    /// Fetch the oldest pending event (FIFO).
    pub fn dequeue_next_event(&self) -> SqlResult<Option<(i64, String, String, Option<String>)>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, path, event_type, rename_to
             FROM file_events
             ORDER BY id ASC
             LIMIT 1",
        )?;
        let mut rows = stmt.query([])?;
        if let Some(row) = rows.next()? {
            Ok(Some((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)))
        } else {
            Ok(None)
        }
    }

    /// Delete an event row after successful processing.
    pub fn delete_event(&self, id: i64) -> SqlResult<()> {
        self.conn
            .execute("DELETE FROM file_events WHERE id = ?1", params![id])?;
        Ok(())
    }

    /// Count pending events (for UI status display).
    pub fn pending_event_count(&self) -> SqlResult<u64> {
        let count: u64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM file_events", [], |row| row.get(0))?;
        Ok(count)
    }

    /// On startup: re-enqueue any files stuck in 'indexing' as Modify events.
    pub fn reenqueue_interrupted_indexing(&self) -> SqlResult<usize> {
        let stuck: Vec<String> = {
            let mut stmt = self
                .conn
                .prepare("SELECT path FROM files WHERE status = 'indexing'")?;
            let rows = stmt.query_map([], |row| row.get(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        let count = stuck.len();
        for path in &stuck {
            self.enqueue_event(path, "modify", None)?;
        }
        // Reset status so pipeline doesn't double-process
        self.conn.execute(
            "UPDATE files SET status = 'pending' WHERE status = 'indexing'",
            [],
        )?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_upsert_and_get() {
        let db = MetadataDb::open_in_memory().unwrap();
        db.upsert("/tmp/a.txt", "uuid-1", FileStatus::Pending)
            .unwrap();

        assert_eq!(db.get_doc_id("/tmp/a.txt").unwrap(), Some("uuid-1".into()));
        assert_eq!(
            db.get_status("/tmp/a.txt").unwrap(),
            Some(FileStatus::Pending)
        );
    }

    #[test]
    fn test_status_transitions() {
        let db = MetadataDb::open_in_memory().unwrap();
        db.upsert("/tmp/b.txt", "uuid-2", FileStatus::Pending)
            .unwrap();

        db.mark_indexing("/tmp/b.txt").unwrap();
        assert_eq!(
            db.get_status("/tmp/b.txt").unwrap(),
            Some(FileStatus::Indexing)
        );

        db.mark_indexed("/tmp/b.txt").unwrap();
        assert_eq!(
            db.get_status("/tmp/b.txt").unwrap(),
            Some(FileStatus::Indexed)
        );

        db.mark_tombstone("/tmp/b.txt").unwrap();
        assert_eq!(
            db.get_status("/tmp/b.txt").unwrap(),
            Some(FileStatus::Tombstone)
        );
    }

    #[test]
    fn test_count_by_status() {
        let db = MetadataDb::open_in_memory().unwrap();
        db.upsert("/a", "1", FileStatus::Pending).unwrap();
        db.upsert("/b", "2", FileStatus::Pending).unwrap();
        db.upsert("/c", "3", FileStatus::Indexed).unwrap();

        assert_eq!(db.count_by_status(FileStatus::Pending).unwrap(), 2);
        assert_eq!(db.count_by_status(FileStatus::Indexed).unwrap(), 1);
        assert_eq!(db.total_count().unwrap(), 3);
    }

    #[test]
    fn test_recover_indexing() {
        let db = MetadataDb::open_in_memory().unwrap();
        db.upsert("/a", "1", FileStatus::Indexing).unwrap();
        db.upsert("/b", "2", FileStatus::Indexing).unwrap();
        db.upsert("/c", "3", FileStatus::Indexed).unwrap();

        let recovered = db.recover_indexing_to_pending().unwrap();
        assert_eq!(recovered, 2);
        assert_eq!(db.count_by_status(FileStatus::Pending).unwrap(), 2);
        assert_eq!(db.count_by_status(FileStatus::Indexed).unwrap(), 1);
    }

    #[test]
    fn test_remove() {
        let db = MetadataDb::open_in_memory().unwrap();
        db.upsert("/a", "1", FileStatus::Indexed).unwrap();
        db.remove("/a").unwrap();
        assert_eq!(db.get_doc_id("/a").unwrap(), None);
        assert_eq!(db.total_count().unwrap(), 0);
    }

    #[test]
    fn test_upsert_overwrites() {
        let db = MetadataDb::open_in_memory().unwrap();
        db.upsert("/a", "uuid-old", FileStatus::Pending).unwrap();
        db.upsert("/a", "uuid-new", FileStatus::Indexed).unwrap();

        assert_eq!(db.get_doc_id("/a").unwrap(), Some("uuid-new".into()));
        assert_eq!(db.get_status("/a").unwrap(), Some(FileStatus::Indexed));
        assert_eq!(db.total_count().unwrap(), 1);
    }
}
