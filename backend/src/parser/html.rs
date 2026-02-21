use super::{Parser, ParserError};
use crate::document::FileEntry;
use std::fs;

/// Parser for HTML files using html2text.
/// Uses Servo's html5ever parser internally, handles malformed HTML gracefully.
pub struct HtmlParser;

/// Terminal width for html2text wrapping.
/// Set high to avoid weird line-wrap artifacts in search snippets.
const HTML_TEXT_WIDTH: usize = 200;

impl Parser for HtmlParser {
    fn parse(&self, entry: &FileEntry) -> Result<String, ParserError> {
        let bytes = fs::read(&entry.path).map_err(|e| ParserError::Io {
            path: entry.path.display().to_string(),
            source: e,
        })?;

        if bytes.is_empty() {
            return Ok(String::new());
        }

        let text = html2text::from_read(&bytes[..], HTML_TEXT_WIDTH).map_err(|e| {
            ParserError::ParseFailed {
                path: entry.path.display().to_string(),
                message: format!("HTML parsing failed: {}", e),
            }
        })?;

        // Normalize: trim trailing whitespace per line, collapse excessive blank lines
        let normalized = text
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n");

        // Collapse 3+ consecutive newlines into 2
        let mut result = String::with_capacity(normalized.len());
        let mut consecutive_newlines = 0;
        for ch in normalized.chars() {
            if ch == '\n' {
                consecutive_newlines += 1;
                if consecutive_newlines <= 2 {
                    result.push(ch);
                }
            } else {
                consecutive_newlines = 0;
                result.push(ch);
            }
        }

        Ok(result.trim().to_string())
    }

    fn supported_extensions(&self) -> &[&str] {
        &["html", "htm", "xhtml"]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::SystemTime;

    #[test]
    fn test_supported_extensions() {
        let parser = HtmlParser;
        let exts = parser.supported_extensions();
        assert!(exts.contains(&"html"));
        assert!(exts.contains(&"htm"));
        assert!(exts.contains(&"xhtml"));
    }

    #[test]
    fn test_parse_simple_html() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("test.html");
        fs::write(
            &path,
            "<html><body><h1>Title</h1><p>Hello world</p></body></html>",
        )
        .unwrap();

        let entry = FileEntry {
            path,
            size: 58,
            mtime: SystemTime::now(),
        };
        let result = HtmlParser.parse(&entry).unwrap();
        assert!(result.contains("Title"));
        assert!(result.contains("Hello world"));
        // Should NOT contain HTML tags
        assert!(!result.contains("<h1>"));
        assert!(!result.contains("<p>"));
    }

    #[test]
    fn test_parse_malformed_html() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("bad.html");
        // Deliberately malformed HTML
        fs::write(&path, "<div>Unclosed <b>bold <p>paragraph</div>").unwrap();

        let entry = FileEntry {
            path,
            size: 40,
            mtime: SystemTime::now(),
        };
        // Should not panic on malformed HTML
        let result = HtmlParser.parse(&entry);
        assert!(result.is_ok());
        let text = result.unwrap();
        assert!(text.contains("Unclosed"));
        assert!(text.contains("bold"));
    }

    #[test]
    fn test_parse_html_strips_scripts_and_styles() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("script.html");
        fs::write(
            &path,
            r#"<html>
            <head><style>body { color: red; }</style></head>
            <body>
                <p>Real content here</p>
                <script>alert('evil');</script>
            </body>
            </html>"#,
        )
        .unwrap();

        let entry = FileEntry {
            path,
            size: 200,
            mtime: SystemTime::now(),
        };
        let result = HtmlParser.parse(&entry).unwrap();
        assert!(result.contains("Real content here"));
        // Scripts and styles should be stripped
        assert!(!result.contains("alert"));
        assert!(!result.contains("color: red"));
    }

    #[test]
    fn test_parse_empty_html() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("empty.html");
        fs::write(&path, b"").unwrap();

        let entry = FileEntry {
            path,
            size: 0,
            mtime: SystemTime::now(),
        };
        let result = HtmlParser.parse(&entry);
        assert!(result.is_ok());
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn test_parse_html_unicode() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("unicode.html");
        fs::write(
            &path,
            "<html><body><p>Ünïcödé: 日本語 🎉 café résumé</p></body></html>",
        )
        .unwrap();

        let entry = FileEntry {
            path,
            size: 100,
            mtime: SystemTime::now(),
        };
        let result = HtmlParser.parse(&entry).unwrap();
        assert!(result.contains("Ünïcödé"));
        assert!(result.contains("日本語"));
        assert!(result.contains("🎉"));
        assert!(result.contains("café"));
    }

    #[test]
    fn test_parse_nonexistent_html() {
        let entry = FileEntry {
            path: PathBuf::from("/does/not/exist.html"),
            size: 0,
            mtime: SystemTime::now(),
        };
        let result = HtmlParser.parse(&entry);
        assert!(result.is_err());
    }
}
