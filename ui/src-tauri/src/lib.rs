use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tauri::State;

use swiftsearch_backend::config::AppConfig;
use swiftsearch_backend::document::{FileStatus, SearchFilters};
use swiftsearch_backend::indexer::TantivyIndexer;
use swiftsearch_backend::metadata::MetadataDb;
use swiftsearch_backend::pipeline;
use swiftsearch_backend::search::SearchEngine;

/// Shared application state managed by Tauri.
/// MetadataDb is wrapped in Mutex because rusqlite::Connection is !Send.
pub struct AppState {
    pub config: AppConfig,
    pub indexer: Arc<TantivyIndexer>,
    pub metadata_db: Mutex<MetadataDb>,
}

// ─── IPC Response Types ──────────────────────────────

#[derive(Serialize)]
pub struct SearchResponse {
    pub results: Vec<SearchResultJson>,
    pub latency_ms: f64,
    pub total: usize,
}

#[derive(Serialize)]
pub struct SearchResultJson {
    pub doc_id: String,
    pub path: String,
    pub score: f32,
    pub snippet: String,
    pub filetype: String,
    pub mtime: String,
    pub size: u64,
}

#[derive(Serialize)]
pub struct IndexStatusResponse {
    pub total: u64,
    pub indexed: u64,
    pub pending: u64,
    pub indexing: u64,
    pub tombstoned: u64,
}

#[derive(Serialize)]
pub struct IndexStatsResponse {
    pub files_indexed: u64,
    pub elapsed_secs: f64,
    pub docs_per_sec: f64,
    pub mb_processed: f64,
}

// ─── Tauri Commands ──────────────────────────────────

#[tauri::command]
fn search(
    state: State<AppState>,
    query: String,
    k: usize,
    extensions: Option<Vec<String>>,
) -> Result<SearchResponse, String> {
    let engine = SearchEngine::new(state.indexer.clone())
        .map_err(|e| format!("Failed to create search engine: {}", e))?;

    let filters = SearchFilters {
        extensions,
        ..Default::default()
    };

    let (results, latency_ms) = engine
        .keyword_search(&query, k, &filters)
        .map_err(|e| format!("Search failed: {}", e))?;

    let total = results.len();
    let results_json: Vec<SearchResultJson> = results
        .into_iter()
        .map(|r| SearchResultJson {
            doc_id: r.doc_id,
            path: r.path,
            score: r.score,
            snippet: r.snippet,
            filetype: r.filetype,
            mtime: r.mtime,
            size: r.size,
        })
        .collect();

    Ok(SearchResponse {
        results: results_json,
        latency_ms,
        total,
    })
}

#[tauri::command]
fn index_directory(state: State<AppState>, path: String) -> Result<IndexStatsResponse, String> {
    let path = PathBuf::from(&path);
    if !path.exists() {
        return Err(format!("Path does not exist: {}", path.display()));
    }

    let db = state
        .metadata_db
        .lock()
        .map_err(|e| format!("Lock error: {}", e))?;

    let stats = pipeline::run_indexing_pipeline(&[path], &state.config, state.indexer.clone(), &db)
        .map_err(|e| format!("Indexing failed: {}", e))?;

    Ok(IndexStatsResponse {
        files_indexed: stats.files_indexed,
        elapsed_secs: stats.elapsed_secs,
        docs_per_sec: stats.docs_per_sec(),
        mb_processed: stats.mb_processed(),
    })
}

#[tauri::command]
fn get_index_status(state: State<AppState>) -> Result<IndexStatusResponse, String> {
    let db = state
        .metadata_db
        .lock()
        .map_err(|e| format!("Lock error: {}", e))?;

    let total = db.total_count().unwrap_or(0);
    let indexed = db.count_by_status(FileStatus::Indexed).unwrap_or(0);
    let pending = db.count_by_status(FileStatus::Pending).unwrap_or(0);
    let indexing = db.count_by_status(FileStatus::Indexing).unwrap_or(0);
    let tombstoned = db.count_by_status(FileStatus::Tombstone).unwrap_or(0);

    Ok(IndexStatusResponse {
        total,
        indexed,
        pending,
        indexing,
        tombstoned,
    })
}

#[tauri::command]
fn open_file(path: String) -> Result<(), String> {
    opener::open(&path).map_err(|e| format!("Failed to open file: {}", e))
}

#[tauri::command]
fn open_folder(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    let folder = p.parent().unwrap_or(&p);
    opener::open(folder.to_string_lossy().as_ref())
        .map_err(|e| format!("Failed to open folder: {}", e))
}

// ─── App Setup ───────────────────────────────────────

pub fn run() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    let config = AppConfig::load(&AppConfig::default_config_path());
    std::fs::create_dir_all(&config.index_dir).ok();

    let tantivy_dir = config.index_dir.join("tantivy");
    let indexer =
        Arc::new(TantivyIndexer::open(&tantivy_dir).expect("Failed to open Tantivy index"));

    let db_path = config.index_dir.join("metadata.db");
    let metadata_db = MetadataDb::open(&db_path).expect("Failed to open metadata database");

    let state = AppState {
        config,
        indexer,
        metadata_db: Mutex::new(metadata_db),
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_opener::init())
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            search,
            index_directory,
            get_index_status,
            open_file,
            open_folder,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
