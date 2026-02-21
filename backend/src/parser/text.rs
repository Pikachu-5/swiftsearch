use super::{Parser, ParserError};
use crate::document::FileEntry;
use std::fs;

/// Parser for plain text and source code files.
/// Reads content as UTF-8 with lossy fallback for non-UTF-8 bytes.
pub struct TextParser;

impl TextParser {
    /// All extensions this parser handles.
    const EXTENSIONS: &[&str] = &[
        // Plain text
        "txt",
        "text",
        "md",
        "markdown",
        "rst",
        "log",
        "csv",
        "tsv",
        // Source code
        "rs",
        "py",
        "js",
        "ts",
        "jsx",
        "tsx",
        "c",
        "cpp",
        "cc",
        "cxx",
        "h",
        "hpp",
        "hxx",
        "java",
        "go",
        "rb",
        "php",
        "swift",
        "kt",
        "kts",
        "scala",
        "cs",
        "fs",
        "vb",
        "lua",
        "r",
        "m",
        "mm",
        "pl",
        "pm",
        "sh",
        "bash",
        "zsh",
        "fish",
        "bat",
        "cmd",
        "ps1",
        "psm1",
        "psd1",
        // Config / data
        "toml",
        "yaml",
        "yml",
        "json",
        "xml",
        "ini",
        "cfg",
        "conf",
        "properties",
        "env",
        "gitignore",
        "dockerignore",
        "editorconfig",
        // Web
        "css",
        "scss",
        "sass",
        "less",
        "sql",
        // Documentation
        "tex",
        "bib",
        "org",
        "adoc",
        "asciidoc",
        // Other text
        "diff",
        "patch",
        "makefile",
        "cmake",
    ];
}

impl Parser for TextParser {
    fn parse(&self, entry: &FileEntry) -> Result<String, ParserError> {
        let bytes = fs::read(&entry.path).map_err(|e| ParserError::Io {
            path: entry.path.display().to_string(),
            source: e,
        })?;

        // UTF-8 with lossy fallback — handles most text files gracefully
        let content = String::from_utf8_lossy(&bytes).into_owned();

        Ok(content)
    }

    fn supported_extensions(&self) -> &[&str] {
        Self::EXTENSIONS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::SystemTime;

    #[test]
    fn test_parse_text_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("hello.txt");
        fs::write(&path, "Hello, world!").unwrap();

        let entry = FileEntry {
            path: path.clone(),
            size: 13,
            mtime: SystemTime::now(),
        };

        let parser = TextParser;
        let content = parser.parse(&entry).unwrap();
        assert_eq!(content, "Hello, world!");
    }

    #[test]
    fn test_parse_utf8_lossy() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("binary.txt");
        // Write some bytes that aren't valid UTF-8
        fs::write(&path, b"hello \xff world").unwrap();

        let entry = FileEntry {
            path: path.clone(),
            size: 13,
            mtime: SystemTime::now(),
        };

        let parser = TextParser;
        let content = parser.parse(&entry).unwrap();
        assert!(content.contains("hello"));
        assert!(content.contains("world"));
    }

    #[test]
    fn test_parse_multiline() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("code.rs");
        let code = "fn main() {\n    println!(\"Hello\");\n}\n";
        fs::write(&path, code).unwrap();

        let entry = FileEntry {
            path: path.clone(),
            size: code.len() as u64,
            mtime: SystemTime::now(),
        };

        let parser = TextParser;
        let content = parser.parse(&entry).unwrap();
        assert_eq!(content, code);
    }

    #[test]
    fn test_supported_extensions() {
        let parser = TextParser;
        let exts = parser.supported_extensions();
        assert!(exts.contains(&"txt"));
        assert!(exts.contains(&"rs"));
        assert!(exts.contains(&"py"));
        assert!(exts.contains(&"md"));
        assert!(!exts.contains(&"pdf"));
    }

    #[test]
    fn test_parse_nonexistent_file() {
        let entry = FileEntry {
            path: PathBuf::from("/definitely/does/not/exist.txt"),
            size: 0,
            mtime: SystemTime::now(),
        };

        let parser = TextParser;
        let result = parser.parse(&entry);
        assert!(result.is_err());
    }
}
