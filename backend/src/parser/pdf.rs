use super::{Parser, ParserError};
use crate::document::FileEntry;
use std::fs;

/// Parser for PDF files using pdf-extract.
/// Handles multi-page PDFs, encrypted PDFs (empty password), and various encodings.
pub struct PdfParser;

impl Parser for PdfParser {
    fn parse(&self, entry: &FileEntry) -> Result<String, ParserError> {
        let bytes = fs::read(&entry.path).map_err(|e| ParserError::Io {
            path: entry.path.display().to_string(),
            source: e,
        })?;

        if bytes.is_empty() {
            return Ok(String::new());
        }

        let text = pdf_extract::extract_text_from_mem(&bytes).map_err(|e| {
            ParserError::ParseFailed {
                path: entry.path.display().to_string(),
                message: format!("PDF extraction failed: {}", e),
            }
        })?;

        // Normalize whitespace: collapse multiple newlines, trim
        let normalized = text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join("\n");

        Ok(normalized)
    }

    fn supported_extensions(&self) -> &[&str] {
        &["pdf"]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::SystemTime;

    #[test]
    fn test_supported_extensions() {
        let parser = PdfParser;
        assert_eq!(parser.supported_extensions(), &["pdf"]);
    }

    #[test]
    fn test_parse_nonexistent_pdf() {
        let entry = FileEntry {
            path: PathBuf::from("/does/not/exist.pdf"),
            size: 0,
            mtime: SystemTime::now(),
        };
        let result = PdfParser.parse(&entry);
        assert!(result.is_err());
        match result.unwrap_err() {
            ParserError::Io { .. } => {} // Expected
            other => panic!("Expected IO error, got: {:?}", other),
        }
    }

    #[test]
    fn test_parse_empty_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("empty.pdf");
        fs::write(&path, b"").unwrap();

        let entry = FileEntry {
            path,
            size: 0,
            mtime: SystemTime::now(),
        };
        let result = PdfParser.parse(&entry);
        // Empty file should return empty string, not panic
        assert!(result.is_ok());
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn test_parse_corrupt_pdf() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("corrupt.pdf");
        fs::write(&path, b"this is not a real PDF file at all").unwrap();

        let entry = FileEntry {
            path,
            size: 34,
            mtime: SystemTime::now(),
        };
        let result = PdfParser.parse(&entry);
        // Corrupt PDF should return an error, not panic
        assert!(result.is_err());
        match result.unwrap_err() {
            ParserError::ParseFailed { .. } => {} // Expected
            other => panic!("Expected ParseFailed, got: {:?}", other),
        }
    }
}
