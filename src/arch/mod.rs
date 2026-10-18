//! Per-architecture mapping from GGUF metadata to the layers the engine runs.

mod qwen3;
mod qwen35;

use crate::gguf::{GgufFile, Value};
use crate::model::ModelError;

/// Everything the engine needs to build and run one model.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchSpec {
    pub arch: String,
    pub hidden: usize,
    pub vocab: usize,
    pub context: usize,
    pub norm_eps: f32,
    pub layers: Vec<LayerSpec>,
    /// Multi-token-prediction layer after the main stack.
    pub mtp: Option<LayerSpec>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerSpec {
    pub mixer: Mixer,
    pub ffn: Ffn,
    pub norms: Norms,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Mixer {
    Attention(Attention),
    DeltaNet(DeltaNet),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Attention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    /// `attn_q` also produces a sigmoid gate for the output, per head.
    pub gate: bool,
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNet {
    pub conv_kernel: usize,
    pub k_heads: usize,
    pub k_dim: usize,
    pub v_heads: usize,
    pub v_dim: usize,
}

impl DeltaNet {
    pub fn channels(&self) -> usize {
        2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Ffn {
    /// `down(silu(gate x) * up x)`.
    SwiGlu { ffn: usize },
}

impl Ffn {
    pub fn width(&self) -> usize {
        match self {
            Ffn::SwiGlu { ffn } => *ffn,
        }
    }
}

/// Block tensor names of the norm before the mixer and before the FFN.
#[derive(Debug, Clone, PartialEq)]
pub struct Norms {
    pub mixer: &'static str,
    pub ffn: &'static str,
}

impl ArchSpec {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        match g.architecture().unwrap_or_default() {
            "qwen35" => qwen35::spec(g),
            "qwen3" => qwen3::spec(g),
            a => Err(ModelError::UnsupportedArchitecture(a.to_string())),
        }
    }

    pub fn attention(&self) -> impl Iterator<Item = &Attention> {
        self.layers
            .iter()
            .chain(&self.mtp)
            .filter_map(|l| match &l.mixer {
                Mixer::Attention(a) => Some(a),
                Mixer::DeltaNet(_) => None,
            })
    }

    /// Whether any layer carries recurrent state, so rewinds need snapshots.
    pub fn recurrent(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.mixer, Mixer::DeltaNet(_)))
    }
}

/// Typed reads of `{arch}.{key}` metadata.
pub(crate) struct Meta<'a> {
    g: &'a GgufFile,
    arch: &'a str,
}

impl<'a> Meta<'a> {
    pub fn new(g: &'a GgufFile) -> Self {
        Self {
            g,
            arch: g.architecture().unwrap_or_default(),
        }
    }

    fn missing(&self, key: &str) -> ModelError {
        ModelError::MissingKey(format!("{}.{key}", self.arch))
    }

    pub fn int(&self, key: &str) -> Result<usize, ModelError> {
        self.g
            .arch_get(key)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| self.missing(key))
    }

    pub fn float(&self, key: &str) -> Result<f32, ModelError> {
        self.g
            .arch_get(key)
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| self.missing(key))
    }

    pub fn vocab(&self) -> Result<usize, ModelError> {
        self.g
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .ok_or(ModelError::Tensor {
                name: "token_embd.weight".into(),
                expected: Vec::new(),
            })
    }
}
