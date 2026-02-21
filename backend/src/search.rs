use crate::ann::AnnIndex;
use crate::config::MixWeights;
use crate::document::{ScoreComponents, SearchFilters, SearchResult};
use crate::embedding::EmbeddingManager;
use crate::indexer::TantivyIndexer;
use crate::vector_store::VectorStore;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, QueryParser, TermQuery};
use tantivy::schema::{IndexRecordOption, Value};
use tantivy::{IndexReader, TantivyDocument};

/// Search engine wrapping Tantivy for keyword search.
pub struct SearchEngine {
    indexer: Arc<TantivyIndexer>,
    reader: IndexReader,
}

impl SearchEngine {
    pub fn new(indexer: Arc<TantivyIndexer>) -> Result<Self, tantivy::TantivyError> {
        let reader = indexer.reader()?;
        Ok(Self { indexer, reader })
    }

    /// Reload the reader to pick up new commits.
    pub fn reload(&self) -> Result<(), tantivy::TantivyError> {
        self.reader.reload()
    }

    /// Execute a keyword search query.
    pub fn keyword_search(
        &self,
        query_str: &str,
        k: usize,
        filters: &SearchFilters,
    ) -> Result<(Vec<SearchResult>, f64), tantivy::TantivyError> {
        let start = Instant::now();

        let searcher = self.reader.searcher();
        let index = self.indexer.index();

        // Build the main content query
        let query_parser = QueryParser::for_index(
            index,
            vec![self.indexer.field_content, self.indexer.field_filename],
        );

        let user_query = query_parser.parse_query(query_str)?;

        // Build filter sub-queries
        let mut sub_queries: Vec<(Occur, Box<dyn tantivy::query::Query>)> =
            vec![(Occur::Must, user_query)];

        // Extension filter
        if let Some(ref exts) = filters.extensions {
            if !exts.is_empty() {
                let ext_queries: Vec<(Occur, Box<dyn tantivy::query::Query>)> = exts
                    .iter()
                    .map(|ext| {
                        let term = tantivy::Term::from_field_text(self.indexer.field_filetype, ext);
                        let tq: Box<dyn tantivy::query::Query> =
                            Box::new(TermQuery::new(term, IndexRecordOption::Basic));
                        (Occur::Should, tq)
                    })
                    .collect();
                let ext_bool = BooleanQuery::new(ext_queries);
                sub_queries.push((Occur::Must, Box::new(ext_bool)));
            }
        }

        let final_query = BooleanQuery::new(sub_queries);

        // Execute search
        let top_docs = searcher.search(&final_query, &TopDocs::with_limit(k))?;

        if top_docs.is_empty() {
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            return Ok((Vec::new(), elapsed));
        }

        // Find max BM25 score for normalization
        let max_score = top_docs
            .iter()
            .map(|(score, _)| *score)
            .fold(f32::NEG_INFINITY, f32::max);
        let max_score = if max_score > 0.0 { max_score } else { 1.0 };

        // Tokenize query for simple snippet highlighting
        let query_terms: Vec<String> = query_str
            .split_whitespace()
            .map(|t| t.to_lowercase())
            .collect();

        let mut results = Vec::with_capacity(top_docs.len());
        for (score, doc_address) in &top_docs {
            let retrieved: TantivyDocument = searcher.doc(*doc_address)?;

            let path = get_text_field(&retrieved, self.indexer.field_path);
            let doc_id = get_text_field(&retrieved, self.indexer.field_doc_id);
            let filetype = get_text_field(&retrieved, self.indexer.field_filetype);
            let mtime = get_text_field(&retrieved, self.indexer.field_mtime);
            let size = get_u64_field(&retrieved, self.indexer.field_size);

            // Generate snippet from stored content
            let stored_content = get_text_field(&retrieved, self.indexer.field_stored_content);
            let snippet = generate_snippet(&stored_content, &query_terms, 200);

            let normalized_keyword = score / max_score;

            results.push(SearchResult {
                doc_id,
                path,
                score: normalized_keyword,
                score_components: ScoreComponents {
                    keyword: normalized_keyword,
                    semantic: 0.0, // Phase 3
                },
                snippet,
                filetype,
                mtime,
                size,
            });
        }

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok((results, elapsed_ms))
    }

    /// Hybrid search: BM25 keyword search + semantic ANN search → rank fusion.
    ///
    /// If `semantic` is `None` or any semantic component fails, falls back to
    /// keyword-only results. Lexical search is never blocked by semantic failures.
    ///
    /// Score normalization:
    ///   normalized_keyword  = bm25 / max_bm25
    ///   normalized_semantic = (cosine + 1.0) / 2.0   (cosine ∈ [−1, 1])
    ///   final_score         = w_kw * normalized_keyword + w_sem * normalized_semantic
    pub fn hybrid_search(
        &self,
        query_str: &str,
        k: usize,
        filters: &SearchFilters,
        semantic: Option<(&EmbeddingManager, &Mutex<AnnIndex>, &Mutex<VectorStore>)>,
        weights: &MixWeights,
    ) -> Result<(Vec<SearchResult>, f64), tantivy::TantivyError> {
        let start = Instant::now();

        // --- Step 1: Lexical search ---
        let (kw_results, _) = self.keyword_search(query_str, k, filters)?;

        // If no semantic component or empty keyword results, return lexical only
        let Some((embedder, ann_mutex, _store_mutex)) = semantic else {
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            return Ok((kw_results, elapsed));
        };

        // --- Step 2: Semantic search (with graceful fallback) ---
        let ann_results: Vec<(u64, f32)> = match embedder.embed_query(query_str) {
            Ok(query_vec) => {
                let ann = ann_mutex.lock().unwrap_or_else(|p| p.into_inner());
                ann.search(&query_vec, k)
            }
            Err(e) => {
                log::warn!("Embedding query failed, using lexical-only: {}", e);
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                return Ok((kw_results, elapsed));
            }
        };

        // --- Step 3: Normalize keyword scores ---
        // kw_results are already normalized (score = bm25/max_bm25) from keyword_search
        // Build a map: doc_id → SearchResult for easy lookup
        let mut merged: HashMap<String, SearchResult> = HashMap::new();

        for mut result in kw_results {
            let kw_score = result.score_components.keyword;
            result.score_components = ScoreComponents {
                keyword: kw_score,
                semantic: 0.0,
            };
            result.score = (weights.keyword * kw_score as f64) as f32;
            merged.insert(result.doc_id.clone(), result);
        }

        // --- Step 4: Normalize semantic scores and fuse ---
        if !ann_results.is_empty() {
            for (vector_id, cosine_similarity) in ann_results {
                // normalized_semantic = (cosine + 1.0) / 2.0
                let norm_sem = ((cosine_similarity + 1.0) / 2.0) as f64;
                let sem_contribution = weights.semantic * norm_sem;

                // Map vector_id → doc_id via metadata
                // In Phase 3 full integration, vector_id maps to doc_id via SQLite.
                // Here we use vector_id as a string doc_id placeholder for non-pipeline use.
                let vid_str = vector_id.to_string();

                if let Some(result) = merged.get_mut(&vid_str) {
                    // Exists in both: combine scores
                    result.score_components.semantic = norm_sem as f32;
                    result.score += (weights.semantic * norm_sem) as f32;
                } else {
                    // Semantic-only result: create a minimal entry
                    merged.insert(
                        vid_str.clone(),
                        SearchResult {
                            doc_id: vid_str,
                            path: String::new(),
                            score: (weights.semantic * norm_sem) as f32,
                            score_components: ScoreComponents {
                                keyword: 0.0,
                                semantic: norm_sem as f32,
                            },
                            snippet: String::new(),
                            filetype: String::new(),
                            mtime: String::new(),
                            size: 0,
                        },
                    );
                }
            }
        }

        // --- Step 5: Sort by final score descending, take top k ---
        let mut results: Vec<SearchResult> = merged.into_values().collect();
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(k);

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok((results, elapsed_ms))
    }

    /// Get document count from the index.
    pub fn doc_count(&self) -> u64 {
        let searcher = self.reader.searcher();
        searcher
            .segment_readers()
            .iter()
            .map(|r| r.num_docs() as u64)
            .sum()
    }
}

/// Extract a text field value from a Tantivy document.
fn get_text_field(doc: &TantivyDocument, field: tantivy::schema::Field) -> String {
    doc.get_first(field)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

/// Extract a u64 field value from a Tantivy document.
fn get_u64_field(doc: &TantivyDocument, field: tantivy::schema::Field) -> u64 {
    doc.get_first(field).and_then(|v| v.as_u64()).unwrap_or(0)
}

/// Generate a snippet with basic HTML highlighting of query terms.
fn generate_snippet(content: &str, query_terms: &[String], max_len: usize) -> String {
    if content.is_empty() {
        return String::new();
    }

    let content_lower = content.to_lowercase();

    // Find the best window: the position where the most query terms appear
    let mut best_start = 0;
    let mut best_matches = 0;

    for (i, _) in content_lower.char_indices() {
        let window_end = std::cmp::min(i + max_len, content.len());
        // Find safe UTF-8 boundary
        let window_end = find_char_boundary(content, window_end);
        let window = &content_lower[i..window_end];
        let matches = query_terms
            .iter()
            .filter(|term| window.contains(term.as_str()))
            .count();
        if matches > best_matches {
            best_matches = matches;
            best_start = i;
        }
        if matches == query_terms.len() {
            break; // Found all terms
        }
    }

    let snippet_end = std::cmp::min(best_start + max_len, content.len());
    let snippet_end = find_char_boundary(content, snippet_end);
    let raw_snippet = &content[best_start..snippet_end];

    // Highlight query terms with <b> tags
    let mut result = raw_snippet.to_string();
    for term in query_terms {
        // Case-insensitive replacement with <b> tags
        let mut highlighted = String::new();
        let lower = result.to_lowercase();
        let mut last = 0;
        for (idx, _) in lower.match_indices(term.as_str()) {
            highlighted.push_str(&result[last..idx]);
            highlighted.push_str("<b>");
            highlighted.push_str(&result[idx..idx + term.len()]);
            highlighted.push_str("</b>");
            last = idx + term.len();
        }
        highlighted.push_str(&result[last..]);
        result = highlighted;
    }

    if best_start > 0 {
        result = format!("...{}", result);
    }
    if snippet_end < content.len() {
        result = format!("{}...", result);
    }

    result
}

/// Find the nearest char boundary at or before `pos`.
fn find_char_boundary(s: &str, pos: usize) -> usize {
    let mut p = std::cmp::min(pos, s.len());
    while p > 0 && !s.is_char_boundary(p) {
        p -= 1;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::Document;
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::time::SystemTime;
    use uuid::Uuid;

    fn setup_index_with_docs(docs: Vec<(&str, &str)>) -> (tempfile::TempDir, Arc<TantivyIndexer>) {
        let dir = tempfile::TempDir::new().unwrap();
        let indexer = Arc::new(TantivyIndexer::open(dir.path()).unwrap());
        let mut writer = indexer.writer(50_000_000).unwrap();

        for (path, content) in docs {
            let doc = Document {
                id: Uuid::new_v4(),
                path: PathBuf::from(path),
                mtime: SystemTime::now(),
                size: content.len() as u64,
                content: content.to_string(),
                metadata: HashMap::new(),
            };
            indexer.add_document(&writer, &doc, 8192).unwrap();
        }
        writer.commit().unwrap();
        (dir, indexer)
    }

    #[test]
    fn test_basic_search() {
        let (_dir, indexer) = setup_index_with_docs(vec![
            ("/a.txt", "the quick brown fox"),
            ("/b.txt", "the lazy dog sleeps"),
            ("/c.txt", "fox and dog play together"),
        ]);

        let engine = SearchEngine::new(indexer).unwrap();
        let (results, latency) = engine
            .keyword_search("fox", 10, &SearchFilters::default())
            .unwrap();

        assert!(latency >= 0.0);
        assert_eq!(results.len(), 2);
        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert!(paths.contains(&"/a.txt"));
        assert!(paths.contains(&"/c.txt"));
    }

    #[test]
    fn test_no_results() {
        let (_dir, indexer) = setup_index_with_docs(vec![("/a.txt", "hello world")]);

        let engine = SearchEngine::new(indexer).unwrap();
        let (results, _) = engine
            .keyword_search("nonexistent", 10, &SearchFilters::default())
            .unwrap();

        assert!(results.is_empty());
    }

    #[test]
    fn test_score_normalization() {
        let (_dir, indexer) = setup_index_with_docs(vec![
            ("/a.txt", "fox fox fox fox fox"),
            ("/b.txt", "one fox here"),
        ]);

        let engine = SearchEngine::new(indexer).unwrap();
        let (results, _) = engine
            .keyword_search("fox", 10, &SearchFilters::default())
            .unwrap();

        assert_eq!(results.len(), 2);
        // Top result should have normalized score = 1.0
        assert!((results[0].score - 1.0).abs() < 0.001);
        // Second result should be < 1.0
        assert!(results[1].score < 1.0);
    }

    #[test]
    fn test_extension_filter() {
        let (_dir, indexer) = setup_index_with_docs(vec![
            ("/a.txt", "hello world from text"),
            ("/b.rs", "hello world from rust"),
            ("/c.py", "hello world from python"),
        ]);

        let engine = SearchEngine::new(indexer).unwrap();
        let filters = SearchFilters {
            extensions: Some(vec!["rs".to_string()]),
            ..Default::default()
        };
        let (results, _) = engine.keyword_search("hello", 10, &filters).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].path, "/b.rs");
    }

    #[test]
    fn test_snippet_generation() {
        let snippet = generate_snippet(
            "the quick brown fox jumps over the lazy dog",
            &["fox".to_string()],
            200,
        );
        assert!(snippet.contains("<b>fox</b>"));
    }
}
