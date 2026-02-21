use crate::document::Document;
use std::path::Path;
use std::time::SystemTime;
use tantivy::directory::MmapDirectory;
use tantivy::schema::{Field, Schema, INDEXED, STORED, STRING, TEXT};
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy};

/// Tantivy-based full-text indexer.
/// This is the source of truth for all document metadata.
pub struct TantivyIndexer {
    index: Index,
    pub schema: Schema,
    // Field handles
    pub field_path: Field,
    pub field_content: Field,
    pub field_filename: Field,
    pub field_filetype: Field,
    pub field_mtime: Field,
    pub field_size: Field,
    pub field_doc_id: Field,
    pub field_stored_content: Field,
}

impl TantivyIndexer {
    /// Create or open a Tantivy index at the given directory.
    pub fn open(index_dir: &Path) -> Result<Self, tantivy::TantivyError> {
        std::fs::create_dir_all(index_dir)
            .map_err(|e| tantivy::TantivyError::IoError(std::sync::Arc::new(e)))?;

        let mut schema_builder = Schema::builder();

        // Indexed + stored: path (for exact lookups and display)
        let field_path = schema_builder.add_text_field("path", STRING | STORED);

        // Indexed only: full content for search (NOT stored — too large)
        let field_content = schema_builder.add_text_field("content", TEXT);

        // Stored truncated: first N bytes of content for snippet display
        let field_stored_content = schema_builder.add_text_field("stored_content", STORED);

        // Indexed + stored
        let field_filename = schema_builder.add_text_field("filename", TEXT | STORED);
        let field_filetype = schema_builder.add_text_field("filetype", STRING | STORED);
        let field_mtime = schema_builder.add_text_field("mtime", STRING | STORED);
        let field_size = schema_builder.add_u64_field("size", STORED | INDEXED);
        let field_doc_id = schema_builder.add_text_field("doc_id", STRING | STORED);

        let schema = schema_builder.build();

        let dir = MmapDirectory::open(index_dir)?;
        let index = Index::open_or_create(dir, schema.clone())?;

        Ok(Self {
            index,
            schema,
            field_path,
            field_content,
            field_filename,
            field_filetype,
            field_mtime,
            field_size,
            field_doc_id,
            field_stored_content,
        })
    }

    /// Create an IndexWriter with the given memory budget (in bytes).
    pub fn writer(&self, memory_budget: usize) -> Result<IndexWriter, tantivy::TantivyError> {
        self.index.writer(memory_budget)
    }

    /// Create an IndexReader for lock-free searching.
    pub fn reader(&self) -> Result<IndexReader, tantivy::TantivyError> {
        self.index
            .reader_builder()
            .reload_policy(ReloadPolicy::OnCommitWithDelay)
            .try_into()
    }

    /// Add a document to the index via the given writer.
    /// Content is indexed in full but only the first `max_stored_bytes` are stored.
    pub fn add_document(
        &self,
        writer: &IndexWriter,
        document: &Document,
        max_stored_bytes: usize,
    ) -> Result<(), tantivy::TantivyError> {
        let mtime_str = system_time_to_rfc3339(&document.mtime);
        let filetype = document
            .path
            .extension()
            .map(|e| e.to_string_lossy().to_string())
            .unwrap_or_default();
        let filename = document
            .path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();

        // Truncate stored content to max_stored_bytes for snippet display
        let stored_content = if document.content.len() > max_stored_bytes {
            // Find a safe UTF-8 boundary
            let mut end = max_stored_bytes;
            while end > 0 && !document.content.is_char_boundary(end) {
                end -= 1;
            }
            &document.content[..end]
        } else {
            &document.content
        };

        let tantivy_doc = doc!(
            self.field_path => document.path.to_string_lossy().to_string(),
            self.field_content => document.content.as_str(),
            self.field_stored_content => stored_content,
            self.field_filename => filename,
            self.field_filetype => filetype,
            self.field_mtime => mtime_str,
            self.field_size => document.size,
            self.field_doc_id => document.id.to_string()
        );

        writer.add_document(tantivy_doc)?;
        Ok(())
    }

    /// Delete all documents with the given path.
    pub fn delete_by_path(&self, writer: &IndexWriter, path: &str) {
        let term = tantivy::Term::from_field_text(self.field_path, path);
        writer.delete_term(term);
    }

    /// Delete a document by its doc_id.
    pub fn delete_by_doc_id(&self, writer: &IndexWriter, doc_id: &str) {
        let term = tantivy::Term::from_field_text(self.field_doc_id, doc_id);
        writer.delete_term(term);
    }

    /// Get the underlying Index (for creating readers/searchers externally).
    pub fn index(&self) -> &Index {
        &self.index
    }
}

fn system_time_to_rfc3339(time: &SystemTime) -> String {
    let duration = time
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let dt = chrono::DateTime::from_timestamp(duration.as_secs() as i64, 0).unwrap_or_default();
    dt.to_rfc3339()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;
    use tantivy::collector::TopDocs;
    use tantivy::query::QueryParser;
    use tantivy::schema::Value;
    use tantivy::TantivyDocument;
    use uuid::Uuid;

    fn make_test_doc(path: &str, content: &str) -> Document {
        Document {
            id: Uuid::new_v4(),
            path: PathBuf::from(path),
            mtime: SystemTime::now(),
            size: content.len() as u64,
            content: content.to_string(),
            metadata: HashMap::new(),
        }
    }

    #[test]
    fn test_add_and_search_document() {
        let dir = tempfile::TempDir::new().unwrap();
        let indexer = TantivyIndexer::open(dir.path()).unwrap();
        let mut writer = indexer.writer(50_000_000).unwrap();

        let doc = make_test_doc(
            "/tmp/test.txt",
            "The quick brown fox jumps over the lazy dog",
        );
        indexer.add_document(&writer, &doc, 8192).unwrap();
        writer.commit().unwrap();

        let reader = indexer.reader().unwrap();
        let searcher = reader.searcher();
        let query_parser = QueryParser::for_index(indexer.index(), vec![indexer.field_content]);
        let query = query_parser.parse_query("fox").unwrap();
        let top_docs = searcher.search(&query, &TopDocs::with_limit(10)).unwrap();

        assert_eq!(top_docs.len(), 1);

        let retrieved: TantivyDocument = searcher.doc(top_docs[0].1).unwrap();
        let path_val = retrieved
            .get_first(indexer.field_path)
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(path_val, "/tmp/test.txt");
    }

    #[test]
    fn test_delete_by_path() {
        let dir = tempfile::TempDir::new().unwrap();
        let indexer = TantivyIndexer::open(dir.path()).unwrap();
        let mut writer = indexer.writer(50_000_000).unwrap();

        let doc = make_test_doc("/tmp/del.txt", "delete me please");
        indexer.add_document(&writer, &doc, 8192).unwrap();
        writer.commit().unwrap();

        // Verify it's there
        let reader = indexer.reader().unwrap();
        let searcher = reader.searcher();
        let qp = QueryParser::for_index(indexer.index(), vec![indexer.field_content]);
        let q = qp.parse_query("delete").unwrap();
        let results = searcher.search(&q, &TopDocs::with_limit(10)).unwrap();
        assert_eq!(results.len(), 1);

        // Delete it
        indexer.delete_by_path(&writer, "/tmp/del.txt");
        writer.commit().unwrap();

        let reader2 = indexer.reader().unwrap();
        let searcher2 = reader2.searcher();
        let results2 = searcher2.search(&q, &TopDocs::with_limit(10)).unwrap();
        assert_eq!(results2.len(), 0);
    }

    #[test]
    fn test_stored_content_truncation() {
        let dir = tempfile::TempDir::new().unwrap();
        let indexer = TantivyIndexer::open(dir.path()).unwrap();
        let mut writer = indexer.writer(50_000_000).unwrap();

        let long_content = "hello world test content ".repeat(1000); // ~24KB
        let doc = make_test_doc("/tmp/long.txt", &long_content);
        indexer.add_document(&writer, &doc, 100).unwrap(); // Only store 100 bytes
        writer.commit().unwrap();

        let reader = indexer.reader().unwrap();
        let searcher = reader.searcher();
        let qp = QueryParser::for_index(indexer.index(), vec![indexer.field_content]);
        let q = qp.parse_query("hello").unwrap();
        let results = searcher.search(&q, &TopDocs::with_limit(10)).unwrap();
        assert_eq!(results.len(), 1);

        let retrieved: TantivyDocument = searcher.doc(results[0].1).unwrap();
        let stored = retrieved
            .get_first(indexer.field_stored_content)
            .unwrap()
            .as_str()
            .unwrap();
        assert!(
            stored.len() <= 100,
            "Stored content should be truncated to ~100 bytes, got {}",
            stored.len()
        );
    }
}
