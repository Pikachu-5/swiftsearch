pub mod docx;
pub mod html;
pub mod pdf;
pub mod text;

use crate::document::{Document, FileEntry};
use std::collections::HashMap;
use uuid::Uuid;

/// Trait for file content extractors.
pub trait Parser: Send + Sync {
    /// Extract plain text content from a file.
    fn parse(&self, entry: &FileEntry) -> Result<String, ParserError>;

    /// File extensions this parser handles.
    fn supported_extensions(&self) -> &[&str];
}

#[derive(Debug, thiserror::Error)]
pub enum ParserError {
    #[error("IO error reading {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("Unsupported file type: {0}")]
    Unsupported(String),
    #[error("Parse error for {path}: {message}")]
    ParseFailed { path: String, message: String },
}

/// Registry that dispatches parsing by file extension.
pub struct ParserRegistry {
    parsers: Vec<Box<dyn Parser>>,
}

impl ParserRegistry {
    pub fn new() -> Self {
        let mut registry = Self {
            parsers: Vec::new(),
        };
        // Register built-in parsers
        registry.register(Box::new(text::TextParser));
        registry.register(Box::new(pdf::PdfParser));
        registry.register(Box::new(docx::DocxParser));
        registry.register(Box::new(html::HtmlParser));
        registry
    }

    pub fn register(&mut self, parser: Box<dyn Parser>) {
        self.parsers.push(parser);
    }

    /// Find the appropriate parser for a file extension.
    fn find_parser(&self, extension: &str) -> Option<&dyn Parser> {
        let ext_lower = extension.to_lowercase();
        self.parsers
            .iter()
            .find(|p| p.supported_extensions().iter().any(|e| *e == ext_lower))
            .map(|p| p.as_ref())
    }

    /// Parse a FileEntry into a full Document.
    pub fn parse_entry(&self, entry: &FileEntry) -> Result<Document, ParserError> {
        let extension = entry
            .path
            .extension()
            .map(|e| e.to_string_lossy().to_string())
            .unwrap_or_default();

        let parser = self
            .find_parser(&extension)
            .ok_or_else(|| ParserError::Unsupported(extension.clone()))?;

        let content = parser.parse(entry)?;

        let filename = entry
            .path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();

        let mut metadata = HashMap::new();
        metadata.insert("filename".to_string(), filename);
        metadata.insert("extension".to_string(), extension);

        Ok(Document {
            id: Uuid::new_v4(),
            path: entry.path.clone(),
            mtime: entry.mtime,
            size: entry.size,
            content,
            metadata,
        })
    }

    /// Check if a file extension is supported.
    pub fn is_supported(&self, extension: &str) -> bool {
        self.find_parser(extension).is_some()
    }
}

impl Default for ParserRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::SystemTime;

    #[test]
    fn test_registry_finds_text_parser() {
        let registry = ParserRegistry::new();
        assert!(registry.is_supported("txt"));
        assert!(registry.is_supported("md"));
        assert!(registry.is_supported("rs"));
        assert!(registry.is_supported("py"));
        assert!(registry.is_supported("pdf"));
        assert!(registry.is_supported("docx"));
        assert!(registry.is_supported("html"));
        assert!(registry.is_supported("htm"));
    }

    #[test]
    fn test_parse_entry_creates_document() {
        let dir = tempfile::TempDir::new().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "Hello, world!").unwrap();

        let entry = FileEntry {
            path: file_path.clone(),
            size: 13,
            mtime: SystemTime::now(),
        };

        let registry = ParserRegistry::new();
        let doc = registry.parse_entry(&entry).unwrap();

        assert_eq!(doc.content, "Hello, world!");
        assert_eq!(doc.path, file_path);
        assert_eq!(doc.size, 13);
        assert_eq!(doc.metadata.get("extension").unwrap(), "txt");
    }

    #[test]
    fn test_unsupported_extension() {
        let entry = FileEntry {
            path: PathBuf::from("file.xyz_unsupported"),
            size: 0,
            mtime: SystemTime::now(),
        };

        let registry = ParserRegistry::new();
        let result = registry.parse_entry(&entry);
        assert!(result.is_err());
    }
}
