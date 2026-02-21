use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::SystemTime;
use uuid::Uuid;

/// Lightweight entry emitted by the scanner — only filesystem metadata, no content.
#[derive(Debug, Clone)]
pub struct FileEntry {
    pub path: PathBuf,
    pub size: u64,
    pub mtime: SystemTime,
}

/// Full document produced by a parser — contains extracted text content.
/// Lives only in the pipeline channel, never accumulated into a Vec.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: Uuid,
    pub path: PathBuf,
    #[serde(with = "system_time_serde")]
    pub mtime: SystemTime,
    pub size: u64,
    pub content: String,
    pub metadata: HashMap<String, String>,
}

/// Result returned from a search query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub doc_id: String,
    pub path: String,
    pub score: f32,
    pub score_components: ScoreComponents,
    pub snippet: String,
    pub filetype: String,
    pub mtime: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreComponents {
    pub keyword: f32,
    pub semantic: f32,
}

/// Filters for narrowing search results.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SearchFilters {
    pub extensions: Option<Vec<String>>,
    pub date_from: Option<String>,
    pub date_to: Option<String>,
    pub min_size: Option<u64>,
    pub max_size: Option<u64>,
}

/// Status of a file in the metadata DB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FileStatus {
    Pending,
    Indexing,
    Indexed,
    Tombstone,
}

impl FileStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            FileStatus::Pending => "pending",
            FileStatus::Indexing => "indexing",
            FileStatus::Indexed => "indexed",
            FileStatus::Tombstone => "tombstone",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "pending" => Some(FileStatus::Pending),
            "indexing" => Some(FileStatus::Indexing),
            "indexed" => Some(FileStatus::Indexed),
            "tombstone" => Some(FileStatus::Tombstone),
            _ => None,
        }
    }
}

/// Pipeline statistics collected during indexing.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexingStats {
    pub files_scanned: u64,
    pub files_parsed: u64,
    pub files_indexed: u64,
    pub files_skipped: u64,
    pub files_errored: u64,
    pub bytes_processed: u64,
    pub elapsed_secs: f64,
}

impl IndexingStats {
    pub fn docs_per_sec(&self) -> f64 {
        if self.elapsed_secs > 0.0 {
            self.files_indexed as f64 / self.elapsed_secs
        } else {
            0.0
        }
    }

    pub fn mb_processed(&self) -> f64 {
        self.bytes_processed as f64 / (1024.0 * 1024.0)
    }
}

mod system_time_serde {
    use serde::{self, Deserialize, Deserializer, Serializer};
    use std::time::{SystemTime, UNIX_EPOCH};

    pub fn serialize<S>(time: &SystemTime, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let duration = time.duration_since(UNIX_EPOCH).unwrap_or_default();
        serializer.serialize_u64(duration.as_secs())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<SystemTime, D::Error>
    where
        D: Deserializer<'de>,
    {
        let secs = u64::deserialize(deserializer)?;
        Ok(UNIX_EPOCH + std::time::Duration::from_secs(secs))
    }
}
