use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use swiftsearch_backend::config::AppConfig;
use swiftsearch_backend::document::SearchFilters;
use swiftsearch_backend::indexer::TantivyIndexer;
use swiftsearch_backend::metadata::MetadataDb;
use swiftsearch_backend::pipeline;
use swiftsearch_backend::search::SearchEngine;

#[derive(Parser)]
#[command(
    name = "swiftsearch",
    version,
    about = "High-performance local file search"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Manage the search index
    Index {
        #[command(subcommand)]
        action: IndexAction,
    },
    /// Search the indexed files
    Search {
        /// Search query
        query: String,
        /// Number of results to return
        #[arg(short, long, default_value_t = 10)]
        k: usize,
        /// Output results as JSON
        #[arg(long)]
        json: bool,
        /// Filter by file extensions (comma-separated)
        #[arg(long)]
        ext: Option<String>,
    },
    /// Manage configuration
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
}

#[derive(Subcommand)]
enum IndexAction {
    /// Add a directory to the index
    Add {
        /// Path to directory to index
        path: PathBuf,
        /// Recurse into subdirectories (default: true)
        #[arg(long, default_value_t = true)]
        recursive: bool,
    },
    /// Show indexing status
    Status,
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Show current configuration
    Show,
    /// Set a configuration value
    Set {
        /// Configuration key
        key: String,
        /// Configuration value (JSON)
        value: String,
    },
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    let cli = Cli::parse();
    let config_path = AppConfig::default_config_path();
    let mut config = AppConfig::load(&config_path);

    match cli.command {
        Commands::Index { action } => match action {
            IndexAction::Add { path, recursive: _ } => {
                let path = path.canonicalize().unwrap_or_else(|_| {
                    eprintln!("Error: path does not exist: {}", path.display());
                    std::process::exit(1);
                });

                println!("SwiftSearch — Indexing {}", path.display());
                println!("─────────────────────────────────────────");

                // Ensure index directory exists
                std::fs::create_dir_all(&config.index_dir).ok();

                let tantivy_dir = config.index_dir.join("tantivy");
                let indexer = Arc::new(
                    TantivyIndexer::open(&tantivy_dir).expect("Failed to open Tantivy index"),
                );

                let db_path = config.index_dir.join("metadata.db");
                let metadata_db =
                    MetadataDb::open(&db_path).expect("Failed to open metadata database");

                match pipeline::run_indexing_pipeline(&[path], &config, indexer, &metadata_db) {
                    Ok(stats) => {
                        println!();
                        println!("✓ Indexing complete");
                        println!("  Files scanned:  {}", stats.files_scanned);
                        println!("  Files parsed:   {}", stats.files_parsed);
                        println!("  Files indexed:  {}", stats.files_indexed);
                        println!("  Files skipped:  {}", stats.files_skipped);
                        println!("  Parse errors:   {}", stats.files_errored);
                        println!("  Throughput:     {:.1} docs/sec", stats.docs_per_sec());
                        println!("  Data processed: {:.2} MB", stats.mb_processed());
                        println!("  Time:           {:.2}s", stats.elapsed_secs);
                    }
                    Err(e) => {
                        eprintln!("Error during indexing: {}", e);
                        std::process::exit(1);
                    }
                }
            }
            IndexAction::Status => {
                std::fs::create_dir_all(&config.index_dir).ok();
                let db_path = config.index_dir.join("metadata.db");

                match MetadataDb::open(&db_path) {
                    Ok(db) => {
                        use swiftsearch_backend::document::FileStatus;
                        let total = db.total_count().unwrap_or(0);
                        let indexed = db.count_by_status(FileStatus::Indexed).unwrap_or(0);
                        let pending = db.count_by_status(FileStatus::Pending).unwrap_or(0);
                        let indexing = db.count_by_status(FileStatus::Indexing).unwrap_or(0);
                        let tombstoned = db.count_by_status(FileStatus::Tombstone).unwrap_or(0);

                        println!("SwiftSearch — Index Status");
                        println!("─────────────────────────────────────────");
                        println!("  Total tracked:  {}", total);
                        println!("  Indexed:        {}", indexed);
                        println!("  Pending:        {}", pending);
                        println!("  Indexing:       {}", indexing);
                        println!("  Tombstoned:     {}", tombstoned);
                        println!("  Index dir:      {}", config.index_dir.display());
                    }
                    Err(e) => {
                        eprintln!("No index found or database error: {}", e);
                    }
                }
            }
        },
        Commands::Search {
            query,
            k,
            json,
            ext,
        } => {
            let tantivy_dir = config.index_dir.join("tantivy");
            let indexer = match TantivyIndexer::open(&tantivy_dir) {
                Ok(i) => Arc::new(i),
                Err(e) => {
                    eprintln!(
                        "Error: cannot open index at {}. Have you indexed any files yet?\n{}",
                        tantivy_dir.display(),
                        e
                    );
                    std::process::exit(1);
                }
            };

            let engine = SearchEngine::new(indexer).expect("Failed to create search engine");

            let filters = SearchFilters {
                extensions: ext.map(|e| e.split(',').map(|s| s.trim().to_string()).collect()),
                ..Default::default()
            };

            match engine.keyword_search(&query, k, &filters) {
                Ok((results, latency_ms)) => {
                    if json {
                        let output = serde_json::json!({
                            "query": query,
                            "results": results,
                            "total": results.len(),
                            "latency_ms": latency_ms,
                        });
                        println!("{}", serde_json::to_string_pretty(&output).unwrap());
                    } else {
                        println!(
                            "SwiftSearch — {} result(s) for \"{}\" ({:.1}ms)",
                            results.len(),
                            query,
                            latency_ms
                        );
                        println!("─────────────────────────────────────────");
                        for (i, r) in results.iter().enumerate() {
                            println!("\n{}. {} (score: {:.3})", i + 1, r.path, r.score);
                            println!("   Type: {}  Size: {} bytes", r.filetype, r.size);
                            // Strip HTML tags from snippet for terminal display
                            let plain_snippet = r.snippet.replace("<b>", "").replace("</b>", "");
                            let truncated: String = plain_snippet.chars().take(200).collect();
                            println!("   {}", truncated);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Search error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        Commands::Config { action } => match action {
            ConfigAction::Show => {
                println!("{}", serde_json::to_string_pretty(&config).unwrap());
            }
            ConfigAction::Set { key, value } => {
                // Simple key-value setting for common fields
                match key.as_str() {
                    "max_file_size_mb" => {
                        config.max_file_size_mb = value.parse().unwrap_or_else(|_| {
                            eprintln!("Invalid value for max_file_size_mb");
                            std::process::exit(1);
                        });
                    }
                    "max_parallel_parsers" => {
                        config.max_parallel_parsers = value.parse().unwrap_or_else(|_| {
                            eprintln!("Invalid value for max_parallel_parsers");
                            std::process::exit(1);
                        });
                    }
                    "commit_every_n_docs" => {
                        config.commit_every_n_docs = value.parse().unwrap_or_else(|_| {
                            eprintln!("Invalid value for commit_every_n_docs");
                            std::process::exit(1);
                        });
                    }
                    "watched_paths" => {
                        let paths: Vec<String> =
                            serde_json::from_str(&value).unwrap_or_else(|_| {
                                eprintln!("Invalid JSON array for watched_paths");
                                std::process::exit(1);
                            });
                        config.watched_paths = paths.into_iter().map(PathBuf::from).collect();
                    }
                    other => {
                        eprintln!("Unknown config key: {}", other);
                        eprintln!("Available keys: max_file_size_mb, max_parallel_parsers, commit_every_n_docs, watched_paths");
                        std::process::exit(1);
                    }
                }

                config.save(&config_path).unwrap_or_else(|e| {
                    eprintln!("Failed to save config: {}", e);
                    std::process::exit(1);
                });
                println!("Config updated. Saved to {}", config_path.display());
            }
        },
    }
}
