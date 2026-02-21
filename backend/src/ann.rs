use crate::vector_store::EMBED_DIM;
use hnsw_rs::anndists::dist::DistCosine;
use hnsw_rs::hnsw::{Hnsw, Neighbour};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Errors from the ANN index.
#[derive(Debug, thiserror::Error)]
pub enum AnnError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Serialization error: {0}")]
    Serialization(String),
    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimMismatch { expected: usize, got: usize },
}

/// Configuration for the HNSW ANN index.
#[derive(Debug, Clone)]
pub struct AnnConfig {
    /// Max connections per node. Higher = better recall, more memory.
    pub m: usize,
    /// Build-time search breadth.
    pub ef_construction: usize,
    /// Query-time search breadth. Higher = better recall, slower.
    pub ef_search: usize,
    /// Tombstone fraction that triggers a rebuild (0.0–1.0).
    pub rebuild_threshold: f32,
}

impl Default for AnnConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 200,
            ef_search: 50,
            rebuild_threshold: 0.10,
        }
    }
}

/// HNSW-based Approximate Nearest Neighbor index.
///
/// hnsw_rs `Hnsw<'b, T, D>` requires that inserted data outlives the index.
/// We solve this by storing all inserted vectors in `owned_data: Vec<Vec<f32>>`,
/// so that references into it can be inserted into HNSW safely.
///
/// On rebuild, both `owned_data` and `hnsw` are rebuilt together.
pub struct AnnIndex {
    /// Owned vector storage — HNSW holds references into this.
    owned_data: Vec<Vec<f32>>,
    /// The HNSW graph. Borrows from `owned_data`.
    /// SAFETY: We never mutate `owned_data` after inserting into hnsw
    /// (only append and rebuild together). The lifetime is actually 'self.
    hnsw: Hnsw<'static, f32, DistCosine>,
    tombstones: HashSet<u64>,
    index_dir: PathBuf,
    config: AnnConfig,
}

impl AnnIndex {
    /// Open (or create) an ANN index in `index_dir`.
    pub fn open(index_dir: &Path, config: AnnConfig) -> Result<Self, AnnError> {
        std::fs::create_dir_all(index_dir)?;

        let tombstone_path = index_dir.join("tombstones.bin");
        let tombstones = if tombstone_path.exists() {
            let bytes = std::fs::read(&tombstone_path)?;
            bincode::deserialize::<HashSet<u64>>(&bytes).unwrap_or_default()
        } else {
            HashSet::new()
        };

        let hnsw = Hnsw::<'static, f32, DistCosine>::new(
            config.m,
            1_000_000,
            16,
            config.ef_construction,
            DistCosine {},
        );

        Ok(Self {
            owned_data: Vec::new(),
            hnsw,
            tombstones,
            index_dir: index_dir.to_path_buf(),
            config,
        })
    }

    /// Insert a vector with the given `vector_id`.
    pub fn insert(&mut self, id: u64, vec: &[f32]) -> Result<(), AnnError> {
        if vec.len() != EMBED_DIM {
            return Err(AnnError::DimMismatch {
                expected: EMBED_DIM,
                got: vec.len(),
            });
        }

        // Push to owned storage
        self.owned_data.push(vec.to_vec());
        let idx = self.owned_data.len() - 1;

        // Insert reference into HNSW. We transmute the lifetime to 'static
        // because `owned_data` is owned by `self` and stable after push
        // (we never remove; only rebuild replaces both fields together).
        // SAFETY: `v` is a reference into `self.owned_data[idx]` which lives
        // as long as `self`. We mark it 'static here because Hnsw requires
        // 'static data when stored in a 'static Hnsw. This is safe as long as
        // we never insert into hnsw after freeing owned_data (rebuild does both atomically).
        let v: &'static Vec<f32> = unsafe { &*(&self.owned_data[idx] as *const Vec<f32>) };
        self.hnsw.insert((v.as_slice(), id as usize));
        Ok(())
    }

    /// Search for the `k` nearest neighbors to `query`.
    /// Returns `(vector_id, cosine_similarity)` pairs, excluding tombstones.
    /// hnsw_rs uses cosine *distance* [0, 2]; similarity = 1 - distance.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(u64, f32)> {
        if query.len() != EMBED_DIM || self.owned_data.is_empty() {
            return Vec::new();
        }

        let fetch_k = (k + self.tombstones.len() + 1).max(k * 2);
        let neighbours: Vec<Neighbour> = self.hnsw.search(query, fetch_k, self.config.ef_search);

        neighbours
            .into_iter()
            .filter_map(|n| {
                let id = n.d_id as u64;
                if self.tombstones.contains(&id) {
                    None
                } else {
                    // cosine distance [0,2] → similarity [-1, 1]
                    let similarity = 1.0 - n.distance;
                    Some((id, similarity))
                }
            })
            .take(k)
            .collect()
    }

    /// Mark a vector id as deleted (soft delete).
    pub fn tombstone(&mut self, id: u64) {
        self.tombstones.insert(id);
    }

    /// Fraction of total entries that are tombstoned.
    pub fn tombstone_ratio(&self) -> f32 {
        let total = self.owned_data.len();
        if total == 0 {
            return 0.0;
        }
        self.tombstones.len() as f32 / total as f32
    }

    /// Whether the index should be rebuilt.
    pub fn needs_rebuild(&self) -> bool {
        self.tombstone_ratio() > self.config.rebuild_threshold
    }

    /// Rebuild the HNSW from the given vectors (skipping tombstones).
    /// Takes `(id, vec)` pairs — typically from `VectorStore::iter_all()`.
    pub fn rebuild(&mut self, all_vecs: Vec<(u64, Vec<f32>)>) -> Result<(), AnnError> {
        log::info!(
            "Rebuilding ANN index ({} tombstones / {} total)",
            self.tombstones.len(),
            self.owned_data.len()
        );

        let new_hnsw = Hnsw::<'static, f32, DistCosine>::new(
            self.config.m,
            1_000_000,
            16,
            self.config.ef_construction,
            DistCosine {},
        );

        let mut new_data: Vec<Vec<f32>> = Vec::new();
        for (id, vec) in &all_vecs {
            if !self.tombstones.contains(id) {
                new_data.push(vec.clone());
                let idx = new_data.len() - 1;
                let v: &'static Vec<f32> = unsafe { &*(&new_data[idx] as *const Vec<f32>) };
                new_hnsw.insert((v.as_slice(), *id as usize));
            }
        }

        self.owned_data = new_data;
        self.hnsw = new_hnsw;
        self.tombstones.clear();

        log::info!(
            "ANN rebuild complete: {} active vectors",
            self.owned_data.len()
        );
        self.save_tombstones()?;
        Ok(())
    }

    /// Persist tombstones to disk.
    pub fn save_tombstones(&self) -> Result<(), AnnError> {
        let bytes = bincode::serialize(&self.tombstones)
            .map_err(|e| AnnError::Serialization(e.to_string()))?;
        std::fs::write(self.index_dir.join("tombstones.bin"), bytes)?;
        Ok(())
    }

    /// Number of live (non-tombstoned) entries.
    pub fn live_count(&self) -> usize {
        self.owned_data.len().saturating_sub(self.tombstones.len())
    }

    /// Total number of inserted entries (including tombstoned).
    pub fn total_count(&self) -> usize {
        self.owned_data.len()
    }

    /// Path to the index directory (for rebuild).
    pub fn index_dir(&self) -> &std::path::Path {
        &self.index_dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::l2_normalize;

    fn make_vec(seed: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBED_DIM];
        for (i, x) in v.iter_mut().enumerate() {
            *x = ((i as f32 + seed) * 0.01).sin();
        }
        l2_normalize(&v)
    }

    #[test]
    fn test_insert_and_search() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = AnnIndex::open(dir.path(), AnnConfig::default()).unwrap();

        let v0 = make_vec(0.0);
        let v1 = make_vec(100.0);
        let v2 = make_vec(200.0);

        idx.insert(0, &v0).unwrap();
        idx.insert(1, &v1).unwrap();
        idx.insert(2, &v2).unwrap();

        let results = idx.search(&v0, 3);
        assert!(!results.is_empty(), "Expected results, got none");
        assert_eq!(results[0].0, 0, "Top result should be id=0 (self)");
        assert!(
            results[0].1 > 0.99,
            "Self-similarity should be ~1.0, got {}",
            results[0].1
        );
    }

    #[test]
    fn test_tombstone_filters_results() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = AnnIndex::open(dir.path(), AnnConfig::default()).unwrap();

        let v0 = make_vec(0.0);
        idx.insert(0, &v0).unwrap();
        idx.insert(1, &make_vec(100.0)).unwrap();

        idx.tombstone(0);

        let results = idx.search(&v0, 5);
        let ids: Vec<u64> = results.iter().map(|(id, _)| *id).collect();
        assert!(!ids.contains(&0), "Tombstoned id=0 should be excluded");
    }

    #[test]
    fn test_tombstone_ratio() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = AnnIndex::open(dir.path(), AnnConfig::default()).unwrap();

        for i in 0..10 {
            idx.insert(i, &make_vec(i as f32)).unwrap();
        }
        assert!((idx.tombstone_ratio() - 0.0).abs() < 1e-6);

        idx.tombstone(0);
        idx.tombstone(1);
        assert!((idx.tombstone_ratio() - 0.2).abs() < 1e-5);
    }

    #[test]
    fn test_needs_rebuild() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut config = AnnConfig::default();
        config.rebuild_threshold = 0.10;
        let mut idx = AnnIndex::open(dir.path(), config).unwrap();

        for i in 0..10 {
            idx.insert(i, &make_vec(i as f32)).unwrap();
        }
        assert!(!idx.needs_rebuild());

        idx.tombstone(0);
        idx.tombstone(1);
        assert!(
            idx.needs_rebuild(),
            "2/10 tombstones should trigger rebuild"
        );
    }

    #[test]
    fn test_dim_mismatch() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = AnnIndex::open(dir.path(), AnnConfig::default()).unwrap();
        let bad = vec![0.0f32; 128];
        let result = idx.insert(0, &bad);
        assert!(matches!(result, Err(AnnError::DimMismatch { .. })));
    }

    #[test]
    fn test_tombstone_persistence() {
        let dir = tempfile::TempDir::new().unwrap();

        {
            let mut idx = AnnIndex::open(dir.path(), AnnConfig::default()).unwrap();
            idx.insert(0, &make_vec(0.0)).unwrap();
            idx.tombstone(0);
            idx.save_tombstones().unwrap();
        }

        let idx2 = AnnIndex::open(dir.path(), AnnConfig::default()).unwrap();
        assert!(
            idx2.tombstones.contains(&0),
            "Tombstone 0 should persist across open"
        );
    }

    #[test]
    fn test_rebuild_clears_tombstones() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = AnnIndex::open(dir.path(), AnnConfig::default()).unwrap();

        let v0 = make_vec(0.0);
        let v1 = make_vec(100.0);
        idx.insert(0, &v0).unwrap();
        idx.insert(1, &v1).unwrap();
        idx.tombstone(0);
        assert!(idx.needs_rebuild());

        // Rebuild with only non-tombstoned vector
        idx.rebuild(vec![(0, v0), (1, v1)]).unwrap();

        assert!(!idx.needs_rebuild(), "After rebuild, no tombstones");
        assert_eq!(idx.live_count(), 1, "Only id=1 should survive");
    }

    #[test]
    fn test_empty_search_returns_empty() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = AnnIndex::open(dir.path(), AnnConfig::default()).unwrap();
        let query = make_vec(0.0);
        let results = idx.search(&query, 5);
        assert!(results.is_empty(), "Empty index should return no results");
    }
}
