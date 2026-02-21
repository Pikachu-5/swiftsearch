use rand::Rng;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use swiftsearch_backend::config::AppConfig;
use swiftsearch_backend::document::SearchFilters;
use swiftsearch_backend::indexer::TantivyIndexer;
use swiftsearch_backend::metadata::MetadataDb;
use swiftsearch_backend::pipeline;
use swiftsearch_backend::search::SearchEngine;

// ═══════════════════════════════════════════════════════════════════
// Benchmark Runner
// ═══════════════════════════════════════════════════════════════════

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn"))
        .format_timestamp_millis()
        .init();

    println!("╔══════════════════════════════════════════════════╗");
    println!("║          SwiftSearch — Benchmark Suite           ║");
    println!("╚══════════════════════════════════════════════════╝\n");

    let bench_dir = tempfile::TempDir::new().expect("Failed to create temp dir");
    let corpus_dir = bench_dir.path().join("corpus");
    let index_dir = bench_dir.path().join("index");
    fs::create_dir_all(&corpus_dir).unwrap();
    fs::create_dir_all(&index_dir).unwrap();

    // ── Generate synthetic corpus ────────────────────────────
    println!("📁 Generating synthetic corpus...\n");

    let corpus_stats = generate_corpus(&corpus_dir, 10_000);
    println!("   Total files:     {:>8}", corpus_stats.total_files);
    println!("   Text files:      {:>8}", corpus_stats.text_files);
    println!("   HTML files:      {:>8}", corpus_stats.html_files);
    println!("   Corrupt files:   {:>8}", corpus_stats.corrupt_files);
    println!("   Unicode files:   {:>8}", corpus_stats.unicode_files);
    println!("   Large files:     {:>8}", corpus_stats.large_files);
    println!(
        "   Total size:      {:>8.1} MB",
        corpus_stats.total_bytes as f64 / 1_048_576.0
    );
    println!();

    // ── Indexing Benchmark ───────────────────────────────────
    println!("🔧 Running indexing benchmark...\n");

    let mut config = AppConfig::default();
    config.index_dir = index_dir.clone();
    config.max_parallel_parsers = num_cpus();
    config.commit_every_n_docs = 1000;
    config.scanner_channel_cap = 512;
    config.parser_channel_cap = 256;

    let tantivy_dir = index_dir.join("tantivy");
    let indexer = Arc::new(TantivyIndexer::open(&tantivy_dir).expect("Failed to open index"));

    let db_path = index_dir.join("metadata.db");
    let metadata_db = MetadataDb::open(&db_path).expect("Failed to open metadata DB");

    let indexing_start = Instant::now();
    let stats = pipeline::run_indexing_pipeline(
        &[corpus_dir.clone()],
        &config,
        indexer.clone(),
        &metadata_db,
    )
    .expect("Indexing pipeline failed");
    let indexing_elapsed = indexing_start.elapsed();

    println!("   ┌─────────────────────────────────────────────┐");
    println!("   │ INDEXING RESULTS                            │");
    println!("   ├─────────────────────────────────────────────┤");
    println!(
        "   │ Files indexed:    {:>8}                  │",
        stats.files_indexed
    );
    println!(
        "   │ Files skipped:    {:>8}                  │",
        stats.files_skipped
    );
    println!(
        "   │ Time:             {:>8.2}s                 │",
        indexing_elapsed.as_secs_f64()
    );
    println!(
        "   │ Throughput:       {:>8.0} docs/sec          │",
        stats.docs_per_sec()
    );
    println!(
        "   │ Data processed:   {:>8.1} MB                │",
        stats.mb_processed()
    );
    println!(
        "   │ Speed:            {:>8.1} MB/sec             │",
        stats.mb_processed() / indexing_elapsed.as_secs_f64().max(0.001)
    );
    println!("   └─────────────────────────────────────────────┘\n");

    // ── Index Size ───────────────────────────────────────────
    println!("💾 Measuring index size...\n");

    let tantivy_size = dir_size(&tantivy_dir);
    let db_size = fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
    let total_index_size = tantivy_size + db_size;

    println!(
        "   Tantivy index:   {:>8.1} MB",
        tantivy_size as f64 / 1_048_576.0
    );
    println!("   SQLite metadata: {:>8.1} KB", db_size as f64 / 1024.0);
    println!(
        "   Total:           {:>8.1} MB",
        total_index_size as f64 / 1_048_576.0
    );
    println!(
        "   Ratio:           {:>8.2}x corpus",
        total_index_size as f64 / corpus_stats.total_bytes.max(1) as f64
    );
    println!();

    // ── Search Latency Benchmark ─────────────────────────────
    println!("🔍 Running search latency benchmark...\n");

    let queries = [
        "function",
        "error handling",
        "configuration",
        "hello world",
        "implementation",
        "日本語",                        // Unicode
        "café résumé",                   // Accented
        "nonexistent_query_xyzzy_12345", // No results
    ];

    let engine = SearchEngine::new(indexer.clone()).expect("Failed to create search engine");
    let filters = SearchFilters::default();

    println!("   {:40} {:>8} {:>8}", "Query", "Latency", "Results");
    println!("   {}", "─".repeat(60));

    let mut total_latency = 0.0;
    let mut total_queries = 0;

    for query in &queries {
        // Warm up
        let _ = engine.keyword_search(query, 50, &filters);

        // Measure over 5 iterations
        let mut latencies = Vec::new();
        let mut result_count = 0;

        for _ in 0..5 {
            let start = Instant::now();
            let (results, _) = engine.keyword_search(query, 50, &filters).unwrap();
            let elapsed = start.elapsed();
            latencies.push(elapsed.as_secs_f64() * 1000.0); // ms
            result_count = results.len();
        }

        let avg_ms = latencies.iter().sum::<f64>() / latencies.len() as f64;
        let min_ms = latencies.iter().cloned().fold(f64::MAX, f64::min);

        println!(
            "   {:40} {:>6.1}ms {:>8}",
            format!("\"{}\"", query),
            avg_ms,
            result_count
        );

        total_latency += avg_ms;
        total_queries += 1;
    }

    println!("   {}", "─".repeat(60));
    println!(
        "   {:40} {:>6.1}ms",
        "Average",
        total_latency / total_queries as f64
    );
    println!();

    // ── Extension Filter Benchmark ───────────────────────────
    println!("🔬 Search with extension filters...\n");

    let ext_queries = [
        ("function", vec!["rs".to_string()]),
        ("function", vec!["py".to_string()]),
        ("content", vec!["html".to_string(), "htm".to_string()]),
    ];

    for (query, exts) in &ext_queries {
        let filters = SearchFilters {
            extensions: Some(exts.clone()),
            ..Default::default()
        };
        let start = Instant::now();
        let (results, _) = engine.keyword_search(query, 50, &filters).unwrap();
        let elapsed = start.elapsed();

        println!(
            "   \"{}\" [ext={:?}]: {} results in {:.1}ms",
            query,
            exts,
            results.len(),
            elapsed.as_secs_f64() * 1000.0
        );
    }

    println!();
    println!("╔══════════════════════════════════════════════════╗");
    println!("║              Benchmark Complete ✓                ║");
    println!("╚══════════════════════════════════════════════════╝");
}

// ═══════════════════════════════════════════════════════════════════
// Corpus Generation
// ═══════════════════════════════════════════════════════════════════

struct CorpusStats {
    total_files: u64,
    text_files: u64,
    html_files: u64,
    corrupt_files: u64,
    unicode_files: u64,
    large_files: u64,
    total_bytes: u64,
}

fn generate_corpus(dir: &Path, target_count: u64) -> CorpusStats {
    let mut rng = rand::thread_rng();
    let mut stats = CorpusStats {
        total_files: 0,
        text_files: 0,
        html_files: 0,
        corrupt_files: 0,
        unicode_files: 0,
        large_files: 0,
        total_bytes: 0,
    };

    // Create subdirectories for variety
    let subdirs = ["src", "docs", "config", "tests", "data", "web", "misc"];
    for sub in &subdirs {
        fs::create_dir_all(dir.join(sub)).unwrap();
    }

    let words = [
        "function",
        "variable",
        "class",
        "struct",
        "method",
        "error",
        "handling",
        "implementation",
        "configuration",
        "server",
        "client",
        "database",
        "query",
        "index",
        "search",
        "document",
        "parser",
        "tokenizer",
        "algorithm",
        "performance",
        "benchmark",
        "testing",
        "debug",
        "release",
        "build",
        "compile",
        "runtime",
        "memory",
        "allocation",
        "buffer",
        "stream",
        "channel",
        "thread",
        "async",
        "hello",
        "world",
        "example",
        "tutorial",
        "guide",
        "reference",
        "module",
    ];

    let extensions = [
        "txt", "md", "rs", "py", "js", "ts", "go", "c", "cpp", "html", "css", "json", "yaml",
        "toml",
    ];

    for i in 0..target_count {
        let subdir = subdirs[i as usize % subdirs.len()];

        // Decide file type
        let file_type: u32 = rng.gen_range(0..100);

        let (filename, content) = if file_type < 3 {
            // 3% corrupt files
            stats.corrupt_files += 1;
            let name = format!("corrupt_{}.dat", i);
            let content: Vec<u8> = (0..rng.gen_range(100..500))
                .map(|_| rng.gen::<u8>())
                .collect();
            (name, content)
        } else if file_type < 8 {
            // 5% unicode-heavy files
            stats.unicode_files += 1;
            let name = format!("unicode_{}.txt", i);
            let content = generate_unicode_content(&words, &mut rng);
            stats.text_files += 1;
            (name, content.into_bytes())
        } else if file_type < 13 {
            // 5% large files (50KB-200KB)
            stats.large_files += 1;
            let ext = extensions[rng.gen_range(0..extensions.len())];
            let name = format!("large_{}.{}", i, ext);
            let size = rng.gen_range(50_000..200_000);
            let content = generate_text_content(&words, size, &mut rng);
            stats.text_files += 1;
            (name, content.into_bytes())
        } else if file_type < 23 {
            // 10% HTML files
            stats.html_files += 1;
            let name = format!("page_{}.html", i);
            let content = generate_html_content(&words, &mut rng);
            (name, content.into_bytes())
        } else {
            // 82% regular text/code files
            stats.text_files += 1;
            let ext = extensions[rng.gen_range(0..extensions.len())];
            let name = format!("file_{}.{}", i, ext);
            let size = rng.gen_range(200..5000);
            let content = generate_text_content(&words, size, &mut rng);
            (name, content.into_bytes())
        };

        let file_path = dir.join(subdir).join(&filename);
        fs::write(&file_path, &content).unwrap();

        stats.total_bytes += content.len() as u64;
        stats.total_files += 1;
    }

    stats
}

fn generate_text_content(words: &[&str], target_size: usize, rng: &mut impl Rng) -> String {
    let mut content = String::with_capacity(target_size + 100);
    let mut line_len = 0;

    while content.len() < target_size {
        let word = words[rng.gen_range(0..words.len())];
        if line_len > 0 {
            content.push(' ');
            line_len += 1;
        }
        content.push_str(word);
        line_len += word.len();

        if line_len > 80 || rng.gen_bool(0.15) {
            content.push('\n');
            line_len = 0;
        }
    }

    content
}

fn generate_unicode_content(words: &[&str], rng: &mut impl Rng) -> String {
    let unicode_samples = [
        "日本語のテキスト",
        "中文内容测试",
        "한국어 텍스트",
        "Ünïcödé tëst",
        "café résumé naïve",
        "🚀 🎉 🔍 📁 💾",
        "математика физика",
        "العربية",
        "हिन्दी पाठ",
        "àáâãäåæçèé",
        "ñöüß",
        "Привет мир",
    ];

    let size = rng.gen_range(500..3000);
    let mut content = String::with_capacity(size);

    while content.len() < size {
        if rng.gen_bool(0.4) {
            content.push_str(unicode_samples[rng.gen_range(0..unicode_samples.len())]);
        } else {
            content.push_str(words[rng.gen_range(0..words.len())]);
        }
        content.push(' ');
        if rng.gen_bool(0.1) {
            content.push('\n');
        }
    }

    content
}

fn generate_html_content(words: &[&str], rng: &mut impl Rng) -> String {
    let mut html = String::from("<!DOCTYPE html>\n<html><head><title>");
    for _ in 0..3 {
        html.push_str(words[rng.gen_range(0..words.len())]);
        html.push(' ');
    }
    html.push_str("</title>\n<style>body { font-family: sans-serif; }</style></head>\n<body>\n");

    let paragraphs = rng.gen_range(3..10);
    for _ in 0..paragraphs {
        html.push_str("<p>");
        let sentence_len = rng.gen_range(10..30);
        for j in 0..sentence_len {
            if j > 0 {
                html.push(' ');
            }
            html.push_str(words[rng.gen_range(0..words.len())]);
        }
        html.push_str("</p>\n");
    }

    html.push_str("<script>console.log('should be stripped');</script>\n");
    html.push_str("</body></html>");
    html
}

fn dir_size(path: &Path) -> u64 {
    let mut total = 0;
    if path.is_dir() {
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    total += dir_size(&p);
                } else {
                    total += entry.metadata().map(|m| m.len()).unwrap_or(0);
                }
            }
        }
    }
    total
}

fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}
