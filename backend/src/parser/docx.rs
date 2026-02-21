use super::{Parser, ParserError};
use crate::document::FileEntry;
use quick_xml::events::Event;
use quick_xml::Reader;
use std::fs;
use std::io::Read;
use zip::ZipArchive;

/// Parser for DOCX files.
/// DOCX is a ZIP archive containing XML. We extract text from word/document.xml
/// by collecting all <w:t> text nodes.
pub struct DocxParser;

impl Parser for DocxParser {
    fn parse(&self, entry: &FileEntry) -> Result<String, ParserError> {
        let bytes = fs::read(&entry.path).map_err(|e| ParserError::Io {
            path: entry.path.display().to_string(),
            source: e,
        })?;

        if bytes.is_empty() {
            return Ok(String::new());
        }

        let cursor = std::io::Cursor::new(&bytes);
        let mut archive = ZipArchive::new(cursor).map_err(|e| ParserError::ParseFailed {
            path: entry.path.display().to_string(),
            message: format!("Not a valid ZIP/DOCX file: {}", e),
        })?;

        // Read word/document.xml — the main content
        let mut document_xml = String::new();
        {
            let mut file = archive
                .by_name("word/document.xml")
                .map_err(|e| ParserError::ParseFailed {
                    path: entry.path.display().to_string(),
                    message: format!("Missing word/document.xml: {}", e),
                })?;
            file.read_to_string(&mut document_xml)
                .map_err(|e| ParserError::Io {
                    path: entry.path.display().to_string(),
                    source: e,
                })?;
        }

        // Parse XML and extract text from <w:t> elements
        let text = extract_text_from_xml(&document_xml);
        Ok(text)
    }

    fn supported_extensions(&self) -> &[&str] {
        &["docx"]
    }
}

/// Extract text from DOCX XML by collecting all <w:t> text nodes.
/// Adds space between paragraph runs to prevent word concatenation.
fn extract_text_from_xml(xml: &str) -> String {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false); // Preserve whitespace in text nodes

    let mut result = String::new();
    let mut in_text_element = false;
    let mut in_paragraph = false;

    loop {
        match reader.read_event() {
            Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                let local_name = e.local_name();
                let name = std::str::from_utf8(local_name.as_ref()).unwrap_or("");

                match name {
                    "t" => {
                        in_text_element = true;
                    }
                    "p" => {
                        // New paragraph — add newline if we already have content
                        if in_paragraph && !result.is_empty() {
                            result.push('\n');
                        }
                        in_paragraph = true;
                    }
                    "tab" => {
                        result.push('\t');
                    }
                    "br" => {
                        result.push('\n');
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(ref e)) => {
                if in_text_element {
                    if let Ok(text) = e.unescape() {
                        // Add space before this run if the last char isn't whitespace
                        // This prevents "HelloWorld" when runs are separate
                        if !result.is_empty()
                            && !result.ends_with(char::is_whitespace)
                            && !text.starts_with(char::is_whitespace)
                        {
                            // Only add space between runs within the same paragraph
                            // Don't add if we just added a newline
                            result.push(' ');
                        }
                        result.push_str(&text);
                    }
                }
            }
            Ok(Event::End(ref e)) => {
                let local_name = e.local_name();
                let name = std::str::from_utf8(local_name.as_ref()).unwrap_or("");
                if name == "t" {
                    in_text_element = false;
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => break, // Stop on XML errors, return what we have
            _ => {}
        }
    }

    result.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::SystemTime;

    #[test]
    fn test_supported_extensions() {
        let parser = DocxParser;
        assert_eq!(parser.supported_extensions(), &["docx"]);
    }

    #[test]
    fn test_extract_text_from_xml_basic() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
            <w:body>
                <w:p>
                    <w:r><w:t>Hello</w:t></w:r>
                    <w:r><w:t>World</w:t></w:r>
                </w:p>
            </w:body>
        </w:document>"#;

        let text = extract_text_from_xml(xml);
        assert_eq!(text, "Hello World");
    }

    #[test]
    fn test_extract_text_preserves_paragraphs() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
            <w:body>
                <w:p><w:r><w:t>First paragraph</w:t></w:r></w:p>
                <w:p><w:r><w:t>Second paragraph</w:t></w:r></w:p>
            </w:body>
        </w:document>"#;

        let text = extract_text_from_xml(xml);
        assert!(text.contains("First paragraph"));
        assert!(text.contains("Second paragraph"));
        assert!(text.contains('\n'));
    }

    #[test]
    fn test_extract_text_unicode() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
            <w:body>
                <w:p><w:r><w:t>Héllo wörld 🚀 日本語</w:t></w:r></w:p>
            </w:body>
        </w:document>"#;

        let text = extract_text_from_xml(xml);
        assert!(text.contains("Héllo"));
        assert!(text.contains("wörld"));
        assert!(text.contains("🚀"));
        assert!(text.contains("日本語"));
    }

    #[test]
    fn test_parse_nonexistent_docx() {
        let entry = FileEntry {
            path: PathBuf::from("/does/not/exist.docx"),
            size: 0,
            mtime: SystemTime::now(),
        };
        let result = DocxParser.parse(&entry);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_empty_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("empty.docx");
        fs::write(&path, b"").unwrap();

        let entry = FileEntry {
            path,
            size: 0,
            mtime: SystemTime::now(),
        };
        let result = DocxParser.parse(&entry);
        assert!(result.is_ok());
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn test_parse_corrupt_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("corrupt.docx");
        fs::write(&path, b"not a zip file at all").unwrap();

        let entry = FileEntry {
            path,
            size: 21,
            mtime: SystemTime::now(),
        };
        let result = DocxParser.parse(&entry);
        assert!(result.is_err());
        match result.unwrap_err() {
            ParserError::ParseFailed { message, .. } => {
                assert!(message.contains("ZIP") || message.contains("zip"));
            }
            other => panic!("Expected ParseFailed, got: {:?}", other),
        }
    }
}
