use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Dimension of embeddings stored in this vector store.
/// Matches all-MiniLM-L6-v2 output (384 f32 values).
pub const EMBED_DIM: usize = 384;

/// Bytes per vector: 384 * 4 bytes (f32).
const STRIDE: u64 = (EMBED_DIM * 4) as u64;

/// Errors from the vector store.
#[derive(Debug, thiserror::Error)]
pub enum VectorStoreError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimMismatch { expected: usize, got: usize },
    #[error("Vector ID {0} out of range")]
    OutOfRange(u64),
}

/// Append-only flat binary store for dense f32 embedding vectors.
///
/// Storage format: raw f32LE, `EMBED_DIM * 4` bytes per vector.
/// `vector_id` is the 0-based row index (byte_offset / STRIDE).
///
/// Thread safety: NOT thread-safe for writes. Use external Mutex.
pub struct VectorStore {
    path: PathBuf,
    file: File,
    count: u64,
}

impl VectorStore {
    /// Open (or create) a vector store at the given path.
    pub fn open(path: &Path) -> Result<Self, VectorStoreError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path)?;

        let len = file.metadata()?.len();
        let count = len / STRIDE;

        Ok(Self {
            path: path.to_path_buf(),
            file,
            count,
        })
    }

    /// Append a vector and return its assigned `vector_id`.
    /// Returns an error if the vector has the wrong dimension.
    pub fn append(&mut self, vec: &[f32]) -> Result<u64, VectorStoreError> {
        if vec.len() != EMBED_DIM {
            return Err(VectorStoreError::DimMismatch {
                expected: EMBED_DIM,
                got: vec.len(),
            });
        }

        self.file.seek(SeekFrom::End(0))?;

        // Convert f32 slice to bytes (little-endian)
        let bytes: Vec<u8> = vec.iter().flat_map(|f| f.to_le_bytes()).collect();
        self.file.write_all(&bytes)?;

        let id = self.count;
        self.count += 1;
        Ok(id)
    }

    /// Read the vector with the given `vector_id`.
    pub fn get(&mut self, id: u64) -> Result<Vec<f32>, VectorStoreError> {
        if id >= self.count {
            return Err(VectorStoreError::OutOfRange(id));
        }

        let offset = id * STRIDE;
        self.file.seek(SeekFrom::Start(offset))?;

        let mut bytes = vec![0u8; STRIDE as usize];
        self.file.read_exact(&mut bytes)?;

        let floats = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok(floats)
    }

    /// Number of vectors stored.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Path to the underlying binary file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Iterate over all (id, vector) pairs.
    /// Reads sequentially from disk — for rebuild operations.
    pub fn iter_all(&mut self) -> Result<Vec<(u64, Vec<f32>)>, VectorStoreError> {
        self.file.seek(SeekFrom::Start(0))?;

        let total = self.count as usize;
        let mut results = Vec::with_capacity(total);

        for id in 0..total as u64 {
            let mut bytes = vec![0u8; STRIDE as usize];
            self.file.read_exact(&mut bytes)?;
            let floats = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            results.push((id, floats));
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_vec(val: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBED_DIM];
        v[0] = val;
        // L2 normalize
        let norm = val.abs().max(1e-12);
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    #[test]
    fn test_append_and_get() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut store = VectorStore::open(&dir.path().join("vecs.bin")).unwrap();

        assert_eq!(store.count(), 0);

        let v0 = make_vec(1.0);
        let id0 = store.append(&v0).unwrap();
        assert_eq!(id0, 0);
        assert_eq!(store.count(), 1);

        let v1 = make_vec(2.0);
        let id1 = store.append(&v1).unwrap();
        assert_eq!(id1, 1);
        assert_eq!(store.count(), 2);

        let got0 = store.get(0).unwrap();
        assert!((got0[0] - v0[0]).abs() < 1e-6);

        let got1 = store.get(1).unwrap();
        assert!((got1[0] - v1[0]).abs() < 1e-6);
    }

    #[test]
    fn test_out_of_range() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut store = VectorStore::open(&dir.path().join("vecs.bin")).unwrap();
        let result = store.get(0);
        assert!(matches!(result, Err(VectorStoreError::OutOfRange(0))));
    }

    #[test]
    fn test_dim_mismatch() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut store = VectorStore::open(&dir.path().join("vecs.bin")).unwrap();
        let bad_vec = vec![0.0f32; 128]; // wrong size
        let result = store.append(&bad_vec);
        assert!(matches!(result, Err(VectorStoreError::DimMismatch { .. })));
    }

    #[test]
    fn test_reopen_persistence() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("vecs.bin");
        let v = make_vec(3.14);

        {
            let mut store = VectorStore::open(&path).unwrap();
            store.append(&v).unwrap();
            assert_eq!(store.count(), 1);
        }

        // Reopen — should see the previously written vector
        let mut store2 = VectorStore::open(&path).unwrap();
        assert_eq!(store2.count(), 1);
        let got = store2.get(0).unwrap();
        assert!((got[0] - v[0]).abs() < 1e-6);
    }

    #[test]
    fn test_iter_all() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut store = VectorStore::open(&dir.path().join("vecs.bin")).unwrap();

        for i in 0..5 {
            store.append(&make_vec(i as f32 + 1.0)).unwrap();
        }

        let all = store.iter_all().unwrap();
        assert_eq!(all.len(), 5);
        for (id, _vec) in &all {
            assert!(*id < 5);
        }
    }
}
