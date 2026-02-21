use crate::config::AppConfig;
use crate::document::{FileEntry, FileStatus, IndexingStats};
use crate::indexer::TantivyIndexer;
use crate::metadata::MetadataDb;
use crate::parser::ParserRegistry;
use crate::scanner;
use log;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

/// Streaming indexing pipeline:
///   Scanner (single thread) → channel → Parser pool (rayon) → channel → Tantivy writer (single thread)
///
/// Back-pressure is automatic via bounded channels.
/// No Vec<Document> accumulation — memory stays bounded.
pub fn run_indexing_pipeline(
    roots: &[PathBuf],
    config: &AppConfig,
    indexer: Arc<TantivyIndexer>,
    metadata_db: &MetadataDb,
) -> Result<IndexingStats, PipelineError> {
    let start = Instant::now();

    // Recover any files stuck in 'indexing' state from a previous crash
    let recovered = metadata_db.recover_indexing_to_pending().unwrap_or(0);
    if recovered > 0 {
        log::info!("Recovered {} files stuck in 'indexing' state", recovered);
    }

    // --- Stage 1: Scanner → FileEntry channel ---
    let (scan_tx, scan_rx) = mpsc::sync_channel::<FileEntry>(config.scanner_channel_cap);
    let scanned_count = Arc::new(AtomicU64::new(0));
    let skipped_count = Arc::new(AtomicU64::new(0));
    let roots_clone = roots.to_vec();
    let excludes_clone = config.exclude_patterns.clone();
    let max_file_bytes = config.max_file_size_bytes();
    let scanned_clone = scanned_count.clone();
    let skipped_clone = skipped_count.clone();

    let scanner_handle = std::thread::Builder::new()
        .name("scanner".into())
        .spawn(move || {
            scanner::scan_directories(
                &roots_clone,
                &excludes_clone,
                max_file_bytes,
                scan_tx,
                scanned_clone,
                skipped_clone,
            );
        })
        .map_err(|e| PipelineError::ThreadSpawn(format!("scanner: {}", e)))?;

    // --- Stage 2: Parser pool → Document channel ---
    let (doc_tx, doc_rx) = mpsc::sync_channel(config.parser_channel_cap);
    let parser_registry = Arc::new(ParserRegistry::new());
    let parsed_count = Arc::new(AtomicU64::new(0));
    let parse_errors = Arc::new(AtomicU64::new(0));
    let bytes_processed = Arc::new(AtomicU64::new(0));
    let max_parsers = config.max_parallel_parsers;

    let parsed_clone = parsed_count.clone();
    let errors_clone = parse_errors.clone();
    let bytes_clone = bytes_processed.clone();

    let parser_handle = std::thread::Builder::new()
        .name("parser-pool".into())
        .spawn(move || {
            // Configure a custom rayon thread pool for parsing
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(max_parsers)
                .thread_name(|i| format!("parser-{}", i))
                .build()
                .expect("Failed to build parser thread pool");

            // Collect entries into batches, process in parallel
            pool.install(|| {
                // Drain the channel and process in parallel
                let entries: Vec<FileEntry> = scan_rx.into_iter().collect();
                entries.into_par_iter().for_each(|entry| {
                    let doc_tx = doc_tx.clone();
                    let registry = &parser_registry;

                    match registry.parse_entry(&entry) {
                        Ok(doc) => {
                            bytes_clone.fetch_add(doc.size, Ordering::Relaxed);
                            parsed_clone.fetch_add(1, Ordering::Relaxed);
                            if doc_tx.send(doc).is_err() {
                                log::debug!("Document channel closed, parser stopping.");
                            }
                        }
                        Err(e) => {
                            log::debug!("Parse error for {}: {}", entry.path.display(), e);
                            errors_clone.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            });
            // doc_tx is dropped here, closing the channel
        })
        .map_err(|e| PipelineError::ThreadSpawn(format!("parser-pool: {}", e)))?;

    // --- Stage 3: Tantivy writer (single thread, this thread) ---
    let mut writer = indexer
        .writer(50_000_000) // 50MB heap
        .map_err(|e| PipelineError::Indexing(e.to_string()))?;

    let indexed_count = Arc::new(AtomicU64::new(0));
    let commit_interval = config.commit_every_n_docs;
    let max_stored = config.max_stored_content_bytes;
    let mut since_last_commit: usize = 0;
    let mut last_commit_time = Instant::now();

    for doc in doc_rx.iter() {
        let path_str = doc.path.to_string_lossy().to_string();
        let doc_id_str = doc.id.to_string();

        // Mark as indexing in metadata
        let _ = metadata_db.upsert(&path_str, &doc_id_str, FileStatus::Indexing);

        // Delete any previous version (by path)
        indexer.delete_by_path(&writer, &path_str);

        // Add to Tantivy
        if let Err(e) = indexer.add_document(&writer, &doc, max_stored) {
            log::warn!("Failed to index {}: {}", path_str, e);
            continue;
        }

        // Mark as indexed in metadata
        let _ = metadata_db.mark_indexed(&path_str);
        indexed_count.fetch_add(1, Ordering::Relaxed);
        since_last_commit += 1;

        // Rolling commit: by count or by time
        let time_since_commit = last_commit_time.elapsed().as_secs();
        if since_last_commit >= commit_interval || time_since_commit >= config.commit_interval_secs
        {
            log::info!(
                "Committing after {} docs (total indexed: {})",
                since_last_commit,
                indexed_count.load(Ordering::Relaxed)
            );
            writer
                .commit()
                .map_err(|e| PipelineError::Indexing(e.to_string()))?;
            since_last_commit = 0;
            last_commit_time = Instant::now();
        }
    }

    // --- Final drain + commit (graceful shutdown) ---
    if since_last_commit > 0 {
        log::info!("Final commit: {} docs since last commit", since_last_commit);
        writer
            .commit()
            .map_err(|e| PipelineError::Indexing(e.to_string()))?;
    }

    // Wait for threads to finish
    scanner_handle
        .join()
        .map_err(|_| PipelineError::ThreadJoin("scanner"))?;
    parser_handle
        .join()
        .map_err(|_| PipelineError::ThreadJoin("parser-pool"))?;

    let elapsed = start.elapsed().as_secs_f64();
    let stats = IndexingStats {
        files_scanned: scanned_count.load(Ordering::Relaxed),
        files_parsed: parsed_count.load(Ordering::Relaxed),
        files_indexed: indexed_count.load(Ordering::Relaxed),
        files_skipped: skipped_count.load(Ordering::Relaxed),
        files_errored: parse_errors.load(Ordering::Relaxed),
        bytes_processed: bytes_processed.load(Ordering::Relaxed),
        elapsed_secs: elapsed,
    };

    log::info!(
        "Indexing pipeline complete: {} files indexed in {:.2}s ({:.1} docs/sec, {:.1} MB processed)",
        stats.files_indexed,
        stats.elapsed_secs,
        stats.docs_per_sec(),
        stats.mb_processed()
    );

    Ok(stats)
}

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("Failed to spawn thread: {0}")]
    ThreadSpawn(String),
    #[error("Thread failed to join: {0}")]
    ThreadJoin(&'static str),
    #[error("Indexing error: {0}")]
    Indexing(String),
}
