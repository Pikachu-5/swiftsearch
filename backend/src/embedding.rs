use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

const EMBED_DIM: usize = 384;
const DEFAULT_MODEL: &str = "sentence-transformers/all-MiniLM-L6-v2";

/// Errors from the embedding subsystem.
#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    #[error("Model load failed: {0}")]
    Load(String),
    #[error("Tokenization failed: {0}")]
    Tokenize(String),
    #[error("Inference failed: {0}")]
    Inference(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// Manages sentence embedding generation via a BERT-family model (candle, pure Rust).
/// Uses all-MiniLM-L6-v2 by default: 384-dim, ~80MB, CPU-friendly.
pub struct EmbeddingManager {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
    batch_size: usize,
}

impl EmbeddingManager {
    /// Load model from a local directory.
    /// The directory must contain: config.json, tokenizer.json, model.safetensors
    pub fn load(model_dir: &Path, batch_size: usize) -> Result<Self, EmbeddingError> {
        let device = Device::Cpu;

        let config_path = model_dir.join("config.json");
        let tokenizer_path = model_dir.join("tokenizer.json");
        let weights_path = model_dir.join("model.safetensors");

        for p in [&config_path, &tokenizer_path, &weights_path] {
            if !p.exists() {
                return Err(EmbeddingError::Load(format!(
                    "Missing model file: {}",
                    p.display()
                )));
            }
        }

        // Load BERT config
        let config_str = std::fs::read_to_string(&config_path)?;
        let bert_config: BertConfig = serde_json::from_str(&config_str)
            .map_err(|e| EmbeddingError::Load(format!("Failed to parse BERT config: {}", e)))?;

        // Load tokenizer
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| EmbeddingError::Load(format!("Failed to load tokenizer: {}", e)))?;

        // Load weights
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)
                .map_err(|e| EmbeddingError::Load(format!("Failed to load weights: {}", e)))?
        };

        let model = BertModel::load(vb, &bert_config)
            .map_err(|e| EmbeddingError::Load(format!("Failed to build BERT model: {}", e)))?;

        Ok(Self {
            model,
            tokenizer,
            device,
            batch_size,
        })
    }

    /// Download model from HuggingFace Hub (blocking, used at startup).
    /// Caches to `cache_dir/model_name`. Returns the local path.
    pub fn download_model(model_name: &str, cache_dir: &Path) -> Result<PathBuf, EmbeddingError> {
        use hf_hub::api::sync::ApiBuilder;

        let api = ApiBuilder::new()
            .with_cache_dir(cache_dir.to_path_buf())
            .build()
            .map_err(|e| EmbeddingError::Load(format!("Failed to create HF API: {}", e)))?;

        let repo = api.model(model_name.to_string());

        // Download required files
        let model_dir = cache_dir
            .join("models--".to_string() + &model_name.replace('/', "--"))
            .join("snapshots");

        // Check if already downloaded
        if model_dir.exists() {
            if let Some(snapshot) = std::fs::read_dir(&model_dir)
                .ok()
                .and_then(|mut d| d.next())
                .and_then(|e| e.ok())
                .map(|e| e.path())
            {
                if snapshot.join("model.safetensors").exists() {
                    log::info!("Model already cached at {}", snapshot.display());
                    return Ok(snapshot);
                }
            }
        }

        log::info!("Downloading {} from HuggingFace Hub...", model_name);

        // Download each file
        let config = repo
            .get("config.json")
            .map_err(|e| EmbeddingError::Load(format!("Failed to download config.json: {}", e)))?;
        let _tokenizer = repo.get("tokenizer.json").map_err(|e| {
            EmbeddingError::Load(format!("Failed to download tokenizer.json: {}", e))
        })?;
        let _weights = repo.get("model.safetensors").map_err(|e| {
            EmbeddingError::Load(format!("Failed to download model.safetensors: {}", e))
        })?;

        // The files are downloaded to the cache; return the parent directory
        let parent = config
            .parent()
            .ok_or_else(|| EmbeddingError::Load("Invalid config path".into()))?
            .to_path_buf();

        log::info!("Model cached at {}", parent.display());
        Ok(parent)
    }

    /// Embed a batch of text strings. Returns one 384-dim L2-normalized vector per input.
    pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let mut all_embeddings = Vec::with_capacity(texts.len());

        // Process in chunks of batch_size to bound memory
        for chunk in texts.chunks(self.batch_size) {
            let embeddings = self.embed_chunk(chunk)?;
            all_embeddings.extend(embeddings);
        }

        Ok(all_embeddings)
    }

    /// Embed a single query string.
    pub fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbeddingError> {
        let results = self.embed_batch(&[query])?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| EmbeddingError::Inference("Empty embedding result".into()))
    }

    /// Expected embedding dimension.
    pub const fn dim() -> usize {
        EMBED_DIM
    }

    /// The default model identifier on HuggingFace Hub.
    pub const fn default_model() -> &'static str {
        DEFAULT_MODEL
    }

    // ── Private ──────────────────────────────────────────────

    fn embed_chunk(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let batch_size = texts.len();

        // Tokenize
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| EmbeddingError::Tokenize(e.to_string()))?;

        // Find max sequence length in batch
        let max_len = encodings.iter().map(|e| e.len()).max().unwrap_or(0);
        if max_len == 0 {
            return Ok(vec![vec![0.0f32; EMBED_DIM]; batch_size]);
        }

        // Build padded input tensors
        let mut input_ids = vec![0u32; batch_size * max_len];
        let mut attention_mask = vec![0u32; batch_size * max_len];
        let mut token_type_ids = vec![0u32; batch_size * max_len];

        for (i, enc) in encodings.iter().enumerate() {
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            let types = enc.get_type_ids();
            let len = ids.len().min(max_len);
            input_ids[i * max_len..i * max_len + len].copy_from_slice(&ids[..len]);
            attention_mask[i * max_len..i * max_len + len].copy_from_slice(&mask[..len]);
            token_type_ids[i * max_len..i * max_len + len].copy_from_slice(&types[..len]);
        }

        let to_tensor = |data: Vec<u32>| -> Result<Tensor, EmbeddingError> {
            Tensor::from_vec(data, (batch_size, max_len), &self.device)
                .map(|t| t.to_dtype(DType::U32).unwrap())
                .map_err(|e| EmbeddingError::Inference(e.to_string()))
        };

        let input_ids_t = to_tensor(input_ids)?;
        let attention_mask_t = to_tensor(attention_mask)?;
        let token_type_ids_t = to_tensor(token_type_ids)?;

        // Forward pass
        let hidden_states = self
            .model
            .forward(&input_ids_t, &token_type_ids_t, Some(&attention_mask_t))
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?;
        // hidden_states: [batch, seq_len, hidden_dim]

        // Mean pooling — weighted by attention mask
        let attention_f32 = attention_mask_t
            .to_dtype(DType::F32)
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?;

        // Expand mask: [batch, seq_len] → [batch, seq_len, hidden_dim]
        let mask_expanded = attention_f32
            .unsqueeze(2)
            .and_then(|m| m.expand(hidden_states.shape()))
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?;

        // Masked sum across seq_len dimension
        let masked = (hidden_states * mask_expanded)
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?;
        let sum = masked
            .sum(1)
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?;

        // Denominator: clamp to avoid div-by-zero
        let denom = attention_f32
            .sum(1)
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?
            .unsqueeze(1)
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?
            .clamp(1e-9_f64, f64::MAX)
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?;

        let pooled = sum
            .broadcast_div(&denom)
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?;
        // pooled: [batch, hidden_dim]

        // L2 normalize each vector
        let pooled_data: Vec<f32> = pooled
            .to_vec2()
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?
            .into_iter()
            .flatten()
            .collect();

        let dim = pooled_data.len() / batch_size;
        let mut result = Vec::with_capacity(batch_size);

        for i in 0..batch_size {
            let start = i * dim;
            let slice = &pooled_data[start..start + dim];
            let normalized = l2_normalize(slice);
            result.push(normalized);
        }

        Ok(result)
    }
}

/// L2-normalize a vector in place. Returns the normalized vector.
pub fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm < 1e-12 {
        return vec.to_vec();
    }
    vec.iter().map(|x| x / norm).collect()
}

/// Cosine similarity between two L2-normalized vectors (dot product).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "Vectors must have equal length");
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l2_normalize_unit_vector() {
        let v = vec![3.0f32, 4.0];
        let n = l2_normalize(&v);
        assert!((n[0] - 0.6).abs() < 1e-6);
        assert!((n[1] - 0.8).abs() < 1e-6);
        // Norm should be 1.0
        let norm: f32 = n.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6, "Norm was {}", norm);
    }

    #[test]
    fn test_l2_normalize_zero_vector() {
        let v = vec![0.0f32; 384];
        let n = l2_normalize(&v);
        // Should not panic or NaN
        assert!(n.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let v: Vec<f32> = l2_normalize(&vec![1.0; 384]);
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-5, "Expected ~1.0, got {}", sim);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let mut a = vec![0.0f32; 384];
        let mut b = vec![0.0f32; 384];
        a[0] = 1.0;
        b[1] = 1.0;
        let sim = cosine_similarity(&a, &b);
        assert!((sim).abs() < 1e-5, "Expected ~0.0, got {}", sim);
    }

    // Note: EmbeddingManager::load tests are integration tests requiring
    // model weights. They live in tests/ directory and are opt-in.
}
