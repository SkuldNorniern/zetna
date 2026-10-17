use std::{error, fmt};

use crate::gguf::{GgufError, GgufFile, Value};
use crate::quant::QuantError;

#[derive(Debug)]
pub enum ModelError {
    UnsupportedArchitecture(String),
    MissingKey(String),
    Tensor { name: String, expected: Vec<u64> },
    Quant(QuantError),
    Gguf(GgufError),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::UnsupportedArchitecture(a) => write!(f, "unsupported architecture {a:?}"),
            ModelError::MissingKey(k) => write!(f, "missing metadata {k}"),
            ModelError::Tensor { name, expected } => {
                write!(f, "tensor {name} missing or not {expected:?}")
            }
            ModelError::Quant(e) => write!(f, "{e}"),
            ModelError::Gguf(e) => write!(f, "{e}"),
        }
    }
}

impl error::Error for ModelError {}

impl From<GgufError> for ModelError {
    fn from(e: GgufError) -> Self {
        ModelError::Gguf(e)
    }
}

impl From<QuantError> for ModelError {
    fn from(e: QuantError) -> Self {
        ModelError::Quant(e)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DenseConfig {
    pub blocks: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub context: usize,
    pub rope_base: f32,
    pub norm_eps: f32,
}

const DENSE_ARCHS: [&str; 1] = ["qwen3"];

impl DenseConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g.architecture().unwrap_or_default();
        if !DENSE_ARCHS.contains(&arch) {
            return Err(ModelError::UnsupportedArchitecture(arch.to_string()));
        }
        let get = |key: &str| -> Result<&Value, ModelError> {
            g.arch_get(key)
                .ok_or_else(|| ModelError::MissingKey(format!("{arch}.{key}")))
        };
        let int = |key: &str| -> Result<usize, ModelError> {
            get(key)?
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| ModelError::MissingKey(format!("{arch}.{key}")))
        };
        let float = |key: &str| -> Result<f32, ModelError> {
            get(key)?
                .as_f64()
                .map(|v| v as f32)
                .ok_or_else(|| ModelError::MissingKey(format!("{arch}.{key}")))
        };
        let hidden = int("embedding_length")?;
        let heads = int("attention.head_count")?;
        let vocab = g
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or(ModelError::Tensor {
                name: "token_embd.weight".into(),
                expected: vec![hidden as u64],
            })? as usize;
        Ok(Self {
            blocks: int("block_count")?,
            hidden,
            ffn: int("feed_forward_length")?,
            heads,
            kv_heads: int("attention.head_count_kv")?,
            head_dim: int("attention.key_length").unwrap_or(hidden / heads),
            vocab,
            context: int("context_length")?,
            rope_base: float("rope.freq_base")?,
            norm_eps: float("attention.layer_norm_rms_epsilon")?,
        })
    }
}

/// Hybrid decoder: gated delta-net blocks with a gated full-attention block
/// every `attention_interval` blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridConfig {
    pub blocks: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub norm_eps: f32,
    pub vocab: usize,
    pub context: usize,
    pub attention_interval: usize,
    pub conv_kernel: usize,
    pub k_heads: usize,
    pub k_dim: usize,
    pub v_heads: usize,
    pub v_dim: usize,
}

impl HybridConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g.architecture().unwrap_or_default();
        if arch != "qwen35" {
            return Err(ModelError::UnsupportedArchitecture(arch.to_string()));
        }
        let missing = |key: &str| ModelError::MissingKey(format!("{arch}.{key}"));
        let int = |key: &str| -> Result<usize, ModelError> {
            g.arch_get(key)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| missing(key))
        };
        let float = |key: &str| -> Result<f32, ModelError> {
            g.arch_get(key)
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .ok_or_else(|| missing(key))
        };
        let hidden = int("embedding_length")?;
        let vocab = g
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or(ModelError::Tensor {
                name: "token_embd.weight".into(),
                expected: vec![hidden as u64],
            })? as usize;
        let v_heads = int("ssm.time_step_rank")?;
        Ok(Self {
            blocks: int("block_count")? - int("nextn_predict_layers").unwrap_or(0),
            hidden,
            ffn: int("feed_forward_length")?,
            heads: int("attention.head_count")?,
            kv_heads: int("attention.head_count_kv")?,
            head_dim: int("attention.key_length")?,
            rope_dims: int("rope.dimension_count")?,
            rope_base: float("rope.freq_base")?,
            norm_eps: float("attention.layer_norm_rms_epsilon")?,
            vocab,
            context: int("context_length")?,
            attention_interval: int("full_attention_interval")?,
            conv_kernel: int("ssm.conv_kernel")?,
            k_heads: int("ssm.group_count")?,
            k_dim: int("ssm.state_size")?,
            v_heads,
            v_dim: int("ssm.inner_size")? / v_heads,
        })
    }

    pub fn is_attention(&self, block: usize) -> bool {
        (block + 1).is_multiple_of(self.attention_interval)
    }
}
