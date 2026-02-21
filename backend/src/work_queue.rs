use std::path::PathBuf;

/// Typed file event consumed by the incremental processor.
#[derive(Debug, Clone)]
pub enum FileEventType {
    Create,
    Modify,
    Delete,
    Rename { to: PathBuf },
}

/// A fully typed event dequeued from the SQLite work queue.
#[derive(Debug, Clone)]
pub struct FileEvent {
    /// SQLite row id — used to delete the row after processing.
    pub id: i64,
    pub path: PathBuf,
    pub event_type: FileEventType,
}

impl FileEventType {
    /// Parse from the string stored in SQLite.
    pub fn from_str(s: &str, rename_to: Option<&str>) -> Option<Self> {
        match s {
            "create" => Some(Self::Create),
            "modify" => Some(Self::Modify),
            "delete" => Some(Self::Delete),
            "rename" => {
                let to = rename_to.map(PathBuf::from)?;
                Some(Self::Rename { to })
            }
            _ => None,
        }
    }

    /// Serialize to the string stored in SQLite.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::Modify => "modify",
            Self::Delete => "delete",
            Self::Rename { .. } => "rename",
        }
    }
}

/// Parse a raw row from `dequeue_next_event` into a typed `FileEvent`.
pub fn parse_event_row(
    id: i64,
    path: String,
    event_type: String,
    rename_to: Option<String>,
) -> Option<FileEvent> {
    let event_type = FileEventType::from_str(&event_type, rename_to.as_deref())?;
    Some(FileEvent {
        id,
        path: PathBuf::from(path),
        event_type,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_create() {
        let ev = parse_event_row(1, "/a.txt".into(), "create".into(), None).unwrap();
        assert!(matches!(ev.event_type, FileEventType::Create));
        assert_eq!(ev.path, PathBuf::from("/a.txt"));
        assert_eq!(ev.id, 1);
    }

    #[test]
    fn test_parse_rename() {
        let ev = parse_event_row(
            2,
            "/old.txt".into(),
            "rename".into(),
            Some("/new.txt".into()),
        )
        .unwrap();
        match ev.event_type {
            FileEventType::Rename { to } => assert_eq!(to, PathBuf::from("/new.txt")),
            _ => panic!("Expected Rename"),
        }
    }

    #[test]
    fn test_parse_rename_without_dest_fails() {
        let result = parse_event_row(3, "/a.txt".into(), "rename".into(), None);
        assert!(result.is_none(), "Rename without rename_to should be None");
    }

    #[test]
    fn test_parse_unknown_type_fails() {
        let result = parse_event_row(4, "/a.txt".into(), "unknown_event".into(), None);
        assert!(result.is_none());
    }

    #[test]
    fn test_event_type_roundtrip() {
        for (s, rename_to) in &[
            ("create", None),
            ("modify", None),
            ("delete", None),
            ("rename", Some("/b.txt")),
        ] {
            let et = FileEventType::from_str(s, rename_to.as_deref()).unwrap();
            assert_eq!(et.as_str(), *s);
        }
    }
}
