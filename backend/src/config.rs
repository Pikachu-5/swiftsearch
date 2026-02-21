use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Application configuration — loaded from config.json.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    /// Directories to index.
    pub watched_paths: Vec<PathBuf>,
    /// Glob patterns to exclude (e.g., "*.tmp", "node_modules/**").
    pub exclude_patterns: Vec<String>,
    /// Where to store the Tantivy index and metadata DB.
    pub index_dir: PathBuf,
    /// Maximum file size to index, in MB. Files larger than this are skipped.
    pub max_file_size_mb: u64,
    /// Number of parallel parser threads.
    pub max_parallel_parsers: usize,
    /// Commit Tantivy index every N documents.
    pub commit_every_n_docs: usize,
    /// Commit Tantivy index at least every N seconds.
    pub commit_interval_secs: u64,
    /// Bounded channel capacity: scanner → parser.
    pub scanner_channel_cap: usize,
    /// Bounded channel capacity: parser → writer.
    pub parser_channel_cap: usize,
    /// Maximum bytes of content to store in Tantivy stored field.
    pub max_stored_content_bytes: usize,
    /// Search result blend weights.
    pub mix_weights: MixWeights,
    /// Semantic search configuration.
    pub semantic: SemanticConfig,
    /// Incremental file watcher configuration.
    pub incremental: IncrementalConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixWeights {
    pub keyword: f64,
    pub semantic: f64,
}

impl Default for MixWeights {
    fn default() -> Self {
        Self {
            keyword: 0.6,
            semantic: 0.4,
        }
    }
}

/// Configuration for semantic (embedding-based) search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticConfig {
    /// Enable semantic search (requires model download on first run).
    pub enabled: bool,
    /// HuggingFace model repo, e.g. "sentence-transformers/all-MiniLM-L6-v2".
    pub model_name: String,
    /// Local directory to cache downloaded model weights.
    pub model_cache_dir: PathBuf,
    /// Documents per embedding batch (affects memory/throughput tradeoff).
    pub batch_size: usize,
    /// HNSW M parameter (connections per node).
    pub ann_m: usize,
    /// HNSW ef_construction (build-time search breadth).
    pub ann_ef_construction: usize,
    /// HNSW ef_search (query-time search breadth).
    pub ann_ef_search: usize,
    /// Tombstone fraction above which ANN rebuild is triggered.
    pub rebuild_threshold: f32,
    /// Bounded channel capacity between Tantivy writer and embedding pool.
    pub embedding_channel_cap: usize,
}

impl Default for SemanticConfig {
    fn default() -> Self {
        Self {
            enabled: false, // Off until user explicitly enables
            model_name: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            model_cache_dir: default_data_dir().join("models"),
            batch_size: 32,
            ann_m: 16,
            ann_ef_construction: 200,
            ann_ef_search: 50,
            rebuild_threshold: 0.10,
            embedding_channel_cap: 64,
        }
    }
}

/// Configuration for the file watcher + incremental indexing pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncrementalConfig {
    /// Enable the file watcher and incremental processor.
    pub enabled: bool,
    /// Milliseconds to wait before flushing a debounced event.
    pub debounce_ms: u64,
    /// Milliseconds between work queue polls.
    pub polling_interval_ms: u64,
    /// Tombstone fraction above which ANN rebuild is triggered (mirrors SemanticConfig).
    pub rebuild_threshold: f32,
}

impl Default for IncrementalConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            debounce_ms: 1000,
            polling_interval_ms: 500,
            rebuild_threshold: 0.10,
        }
    }
}

impl Default for AppConfig {
    fn default() -> Self {
        let index_dir = default_index_dir();
        Self {
            watched_paths: Vec::new(),
            exclude_patterns: default_exclude_patterns(),
            index_dir,
            max_file_size_mb: 50,
            max_parallel_parsers: num_cpus(),
            commit_every_n_docs: 1000,
            commit_interval_secs: 30,
            scanner_channel_cap: 256,
            parser_channel_cap: 128,
            max_stored_content_bytes: 8 * 1024, // 8 KB
            mix_weights: MixWeights::default(),
            semantic: SemanticConfig::default(),
            incremental: IncrementalConfig::default(),
        }
    }
}

impl AppConfig {
    /// Load config from a JSON file, falling back to defaults.
    pub fn load(path: &std::path::Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(contents) => serde_json::from_str(&contents).unwrap_or_else(|e| {
                log::warn!("Failed to parse config file: {e}. Using defaults.");
                Self::default()
            }),
            Err(_) => {
                log::info!(
                    "No config file found at {}. Using defaults.",
                    path.display()
                );
                Self::default()
            }
        }
    }

    /// Save config to a JSON file.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let dir = path.parent().unwrap_or(path);
        std::fs::create_dir_all(dir)?;
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, json)
    }

    /// Returns the max file size in bytes.
    pub fn max_file_size_bytes(&self) -> u64 {
        self.max_file_size_mb * 1024 * 1024
    }

    /// Path to the config file.
    pub fn default_config_path() -> PathBuf {
        default_data_dir().join("config.json")
    }
}

/// Default application data directory.
pub fn default_data_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(appdata).join("SwiftSearch");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("SwiftSearch");
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(".config").join("swiftsearch");
        }
    }
    PathBuf::from(".swiftsearch")
}

fn default_index_dir() -> PathBuf {
    default_data_dir().join("index")
}

fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

fn default_exclude_patterns() -> Vec<String> {
    vec![
        "node_modules/**".into(),
        ".git/**".into(),
        ".hg/**".into(),
        ".svn/**".into(),
        "__pycache__/**".into(),
        "target/**".into(),
        "*.tmp".into(),
        "*.swp".into(),
        "*.lock".into(),
        "$RECYCLE.BIN/**".into(),
        "System Volume Information/**".into(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_default_config() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.max_file_size_mb, 50);
        assert_eq!(cfg.commit_every_n_docs, 1000);
        assert_eq!(cfg.max_stored_content_bytes, 8 * 1024);
        assert!(!cfg.exclude_patterns.is_empty());
    }

    #[test]
    fn test_save_load_roundtrip() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.json");

        let mut cfg = AppConfig::default();
        cfg.watched_paths.push(PathBuf::from("/tmp/test"));
        cfg.max_file_size_mb = 100;

        cfg.save(&path).unwrap();
        let loaded = AppConfig::load(&path);

        assert_eq!(loaded.max_file_size_mb, 100);
        assert_eq!(loaded.watched_paths.len(), 1);
    }
}
