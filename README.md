# SwiftSearch

> Lightning-fast hybrid local file search — BM25 keyword search + BERT semantic embeddings, incremental watching, zero cloud dependency.

[![CI](https://github.com/your-username/swiftsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/swiftsearch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.75%2B-orange.svg)](https://rustup.rs/)

---

## Overview

SwiftSearch indexes your local files and lets you search them with two complementary techniques working together:

- **Lexical search (BM25):** Fast, precise, handles exact terms and filenames well
- **Semantic search (BERT):** Understands meaning — "fix bug" finds "debug issue" — runs fully offline

Results are fused with a configurable weighted blend so you get the best of both.

---

## Features

| Feature                  | Detail                                                                           |
| ------------------------ | -------------------------------------------------------------------------------- |
| **Hybrid Search**        | BM25 + BERT vector search fused by configurable weights                          |
| **Incremental Watching** | `notify` file watcher + debounced SQLite queue — auto re-indexes changes         |
| **Multi-format Parsing** | `.txt`, `.md`, `.rs`, `.py`, `.js`, `.html`, `.pdf`, `.docx` and 10+ more        |
| **No-op Detection**      | `blake3` content hashing — identical saves never trigger re-embedding            |
| **Crash-safe**           | Replace-before-delete ordering; startup re-enqueues interrupted jobs             |
| **Offline Semantic**     | `candle` (pure Rust ML) — no LibTorch, no cloud calls, ~80MB model download once |
| **Desktop UI**           | Tauri-based desktop app (Windows .msi installer)                                 |
| **CLI**                  | `swiftsearch index <path>` / `swiftsearch search <query>`                        |
| **Benchmarked**          | 3,896 docs/sec, 34.1 MB/sec, 0.8ms avg search latency on 10k files               |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                              │
│           Tauri Desktop App          CLI (swiftsearch)              │
└────────────────────────────┬────────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────────┐
│                      swiftsearch-backend                            │
│                                                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ Scanner  │  │  Parser  │  │  Embedding   │  │  Incremental  │  │
│  │(walkdir) │  │ Registry │  │  Manager     │  │  Processor    │  │
│  │          │─▶│pdf/docx/ │─▶│  (candle     │─▶│  (watcher +  │  │
│  │          │  │html/text │  │   BERT)      │  │   debounce)  │  │
│  └──────────┘  └──────────┘  └──────┬───────┘  └───────────────┘  │
│                                     │                               │
│  ┌──────────────────┐  ┌────────────▼────────┐  ┌───────────────┐  │
│  │ Tantivy          │  │   VectorStore       │  │  MetadataDb   │  │
│  │ (BM25 index)     │  │   (f32 flat binary) │  │  (SQLite)     │  │
│  │                  │  │                     │  │               │  │
│  │  field_content   │  │  AnnIndex           │  │  files        │  │
│  │  field_path      │  │  (HNSW, hnsw_rs)    │  │  vector_map   │  │
│  │  field_doc_id    │  │  soft deletes        │  │  file_events  │  │
│  └──────────────────┘  └─────────────────────┘  └───────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ SearchEngine::hybrid_search()                                │   │
│  │   norm_kw  = bm25 / max_bm25                                 │   │
│  │   norm_sem = (cosine + 1) / 2                                │   │
│  │   score    = 0.6 × norm_kw + 0.4 × norm_sem                 │   │
│  └──────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Benchmark Results

Measured on a 10,000-file synthetic corpus (mixed text, HTML, unicode, corrupt, large files) totalling **84.8 MB**.

| Metric                        | Result                                   |
| ----------------------------- | ---------------------------------------- |
| **Indexing throughput**       | **3,896 docs/sec**                       |
| **Data speed**                | 34.1 MB/sec                              |
| **Index size**                | 0.29× corpus (24.7 MB for 84.8 MB input) |
| **Search latency (avg)**      | **0.8 ms** across 8 diverse queries      |
| **Search latency (p99 est.)** | < 5 ms                                   |

Run yourself:

```bash
cargo run -p swiftsearch-bench --release
```

---

## Hybrid Search Explained

SwiftSearch fuses two complementary signals:

```
normalized_keyword  = bm25_score / max_bm25_score        # [0, 1]
normalized_semantic = (cosine_similarity + 1.0) / 2.0    # [0, 1]
final_score         = 0.6 × keyword + 0.4 × semantic
```

**Why this works:**

- BM25 excels at exact term matching ("Cargo.toml", function names, error codes)
- BERT excels at intent matching ("how to fix memory leak" → finds "buffer overflow handling")
- Fusing both means neither alone dominates — you get recall AND precision

Weights are configurable in `config.json`:

```json
{
  "mix_weights": { "keyword": 0.6, "semantic": 0.4 }
}
```

Semantic search is **disabled by default** (`semantic.enabled = false`). When enabled, the model downloads once (~80MB) and runs fully offline.

---

## Incremental Indexing

SwiftSearch watches your directories in real time using OS-native events (`ReadDirectoryChangesW` on Windows, `inotify` on Linux):

```
File System Change
       ↓
notify Watcher  (OS-native, per-platform)
       ↓
Debounce Layer  (1s window, coalesces rapid saves)
       ↓
SQLite Work Queue  (crash-safe FIFO, one row per path)
       ↓
Incremental Processor  (dedicated thread)
       ↓
  ┌───────────────────────────────────────┐
  │ Create: parse → embed → insert        │
  │ Modify: no-op check (blake3 hash)     │
  │         → new embed → insert + tombstone old (atomic) │
  │ Delete: tombstone → remove from index │
  │ Rename: delete+re-add, preserve vector│
  └───────────────────────────────────────┘
```

**Crash safety:** If a crash occurs mid-modify, the processor re-enqueues interrupted files on next startup via `status = 'indexing'` detection. No data loss, no duplicate vectors.

**No-op detection:** Files saved without content change (IDE autosave, metadata touch) are detected via `blake3` hash — no unnecessary re-embedding.

---

## How to Run

### Desktop App (Tauri)

**Prerequisites:** Node.js 18+, Rust 1.75+

```bash
cd ui
npm install
npm run tauri dev      # development
npm run tauri build    # production .msi installer
```

### CLI

```bash
# Build
cargo build --release -p swiftsearch-cli

# Index a directory
./target/release/swiftsearch index ~/Documents

# Search
./target/release/swiftsearch search "memory leak fix"

# Search with filters
./target/release/swiftsearch search "error handling" --ext rs,py --limit 20
```

### Configuration

SwiftSearch reads `config.json` from the app data directory:

- **Windows:** `%APPDATA%\SwiftSearch\config.json`
- **Linux:** `~/.local/share/SwiftSearch/config.json`

```json
{
  "watched_paths": ["C:/Users/you/Documents", "C:/Projects"],
  "exclude_patterns": [".git/**", "node_modules/**", "target/**"],
  "max_file_size_mb": 50,
  "mix_weights": { "keyword": 0.6, "semantic": 0.4 },
  "semantic": {
    "enabled": false,
    "model_name": "sentence-transformers/all-MiniLM-L6-v2"
  },
  "incremental": {
    "enabled": true,
    "debounce_ms": 1000
  }
}
```

---

## Design Decisions

### `candle` over `rust-bert`

`rust-bert` requires LibTorch (~2 GB system dependency with env var setup). `candle` is a pure-Rust ML framework from HuggingFace — ships as a normal Rust binary, model weights downloaded via `hf-hub` on first use, cached in `%APPDATA%/SwiftSearch/models`.

### `hnsw_rs` lifetime pattern

`hnsw_rs 0.3` uses `Hnsw<'b, T, D>` with a lifetime tied to inserted data. `AnnIndex` solves this by owning the data (`Vec<Vec<f32>>`) and using pointer-to-`'static` transmute, which is valid because `owned_data` and `hnsw` are held in the same struct and replaced atomically on rebuild.

### SQLite work queue over in-memory channel

A channel would lose its queue on crash. SQLite's WAL mode gives crash-safe persistence with near-zero overhead. The `path UNIQUE` constraint ensures the queue stays O(1) per unique path regardless of burst event rate.

### Replace-before-delete for Modify

Old vector is tombstoned **after** the new one is inserted and committed. If the process crashes between insert and tombstone, the worst case is a duplicate result (not a missing result). The next `Modify` event fixes it.

### ANN rebuild outside write lock

HNSW rebuild can take seconds for large corpora. Building a new `AnnIndex` struct entirely outside the lock, then doing an atomic `*write_lock = new_ann` (which drops the old struct and its owned data together) ensures search threads are blocked for milliseconds, not seconds.

---

## Project Structure

```
swiftsearch/
├── backend/           # Core library (indexing, search, embedding, watching)
│   └── src/
│       ├── indexer.rs       # Tantivy BM25 indexer
│       ├── search.rs        # SearchEngine (keyword + hybrid)
│       ├── embedding.rs     # candle BERT embeddings
│       ├── vector_store.rs  # Flat f32 binary vector store
│       ├── ann.rs           # HNSW approximate nearest-neighbor
│       ├── watcher.rs       # notify file watcher
│       ├── debounce.rs      # Event coalescing + rename detection
│       ├── work_queue.rs    # Typed work queue over SQLite
│       ├── processor.rs     # Incremental event processor
│       ├── metadata.rs      # SQLite metadata + vector_map + event queue
│       ├── parser/          # PDF, DOCX, HTML, text parsers
│       ├── pipeline.rs      # Bulk indexing pipeline
│       ├── config.rs        # AppConfig, SemanticConfig, IncrementalConfig
│       └── document.rs      # Document, FileEntry, SearchResult types
├── cli/               # CLI frontend
├── ui/                # Tauri desktop app
│   └── src-tauri/
├── bench/             # Benchmark suite (10k-doc synthetic corpus)
└── .github/
    └── workflows/
        ├── ci.yml     # PR gate: fmt/clippy/test/bench
        └── release.yml # Tag-triggered: Tauri .msi + CLI binaries
```

---

## CI / CD

| Event               | Workflow      | Jobs                                                    |
| ------------------- | ------------- | ------------------------------------------------------- |
| PR / push to `main` | `ci.yml`      | fmt → clippy → test → test-release → build → bench gate |
| `v*` tag            | `release.yml` | Tauri .msi + NSIS + CLI binaries → GitHub Release       |

**Benchmark gate:** CI fails if indexing throughput drops below **2,000 docs/sec** — prevents silent performance regressions.

---

## Future Work

- **Phase 6:** Result deduplication tuning, snippet highlighting
- **Distributed mode:** Multiple machines indexing shared NAS
- **Plugin API:** Custom parsers for proprietary formats
- **Re-ranking:** Cross-encoder re-ranking on top-K results
- **macOS support:** Replace `notify` watcher with `FSEvents` native backend

---

## License

MIT — see [LICENSE](LICENSE)
