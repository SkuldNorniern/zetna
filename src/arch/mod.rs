//! Per-architecture mapping from GGUF metadata to the layers the engine runs.

mod gemma4;
mod qwen3;
mod qwen35;
mod qwen3moe;
mod qwen4;

use crate::gguf::{Array, GgufFile, Value};
use crate::model::ModelError;

/// Most experts a MoE layer may have: the gpu router runs one block with a
/// thread per expert.
pub const MAX_EXPERTS: usize = 1024;
/// Largest `expert_used_count` the gpu router keeps per row (`MOE_TOP_K` in
/// moe.hip).
pub const MAX_TOP_K: usize = 16;

fn check_moe(arch: &str, experts: usize, top_k: usize) -> Result<(), ModelError> {
    if experts == 0 || experts > MAX_EXPERTS || top_k == 0 || top_k > MAX_TOP_K.min(experts) {
        return Err(ModelError::UnsupportedArchitecture(format!(
            "{arch} with {experts} experts, {top_k} used"
        )));
    }
    Ok(())
}

/// Everything the engine needs to build and run one model.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchSpec {
    pub arch: String,
    pub hidden: usize,
    pub vocab: usize,
    pub context: usize,
    pub norm_eps: f32,
    /// Factor on the token embeddings.
    pub embed_scale: f32,
    /// `cap * tanh(logits / cap)` on the output.
    pub softcap: Option<f32>,
    pub layers: Vec<LayerSpec>,
    /// Multi-token-prediction layer after the main stack.
    pub mtp: Option<LayerSpec>,
    /// Hyper-connection streams in place of the single residual.
    pub hyper: Option<Hyper>,
    /// Hashed n-gram embeddings added into one layer's residual.
    pub ple: Option<Ple>,
}

/// `streams` parallel residual copies; before each block a learned gate
/// mixes them into one input, and the block output is scattered back into
/// every stream with its own weight. `rank` is the gate's bottleneck.
#[derive(Debug, Clone, PartialEq)]
pub struct Hyper {
    pub streams: usize,
    pub rank: usize,
}

/// Each token gathers `heads` rows of width `dim` from one shared table, at
/// hashes of the n-grams ending at it (sizes 2 up to `ngram`, `per_ngram`
/// heads each), and the block at `layer` mixes them into its residual
/// through a gate and a dilated causal conv of `kernel` taps.
#[derive(Debug, Clone, PartialEq)]
pub struct Ple {
    pub layer: usize,
    pub ngram: usize,
    pub per_ngram: usize,
    pub kernel: usize,
    pub dim: usize,
    pub eos: u32,
    /// Token hashed in place of image rows.
    pub image: u32,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
}

impl Ple {
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.per_ngram
    }

    /// Table row of each head for a token and the tokens before it, newest
    /// first; a missing predecessor or an end-of-sequence token reads as
    /// end-of-sequence from there back.
    pub fn rows(&self, window: &[Option<u32>]) -> Vec<u64> {
        let mut ctx = vec![u64::from(self.eos); self.ngram];
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate() {
            let t = window.get(s).copied().flatten();
            if s == 0 {
                *slot = u64::from(t.unwrap_or(self.eos));
                continue;
            }
            cut = cut || t.is_none_or(|t| t == self.eos);
            if !cut {
                *slot = u64::from(t.unwrap_or(self.eos));
            }
        }
        let mut out = Vec::with_capacity(self.heads());
        for n in 2..=self.ngram {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.multipliers[j]);
            }
            for g in 0..self.per_ngram {
                let h = (n - 2) * self.per_ngram + g;
                out.push(mixed % self.sizes[h] + self.offsets[h]);
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerSpec {
    pub mixer: Mixer,
    pub ffn: Ffn,
    pub norms: Norms,
    /// `layer_output_scale.weight` multiplies the residual after the FFN.
    pub out_scale: bool,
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
    /// Rope angles divided by the model's `rope_freqs.weight`.
    pub rope_factors: bool,
    /// `attn_q` also produces a sigmoid gate for the output, per head.
    pub gate: bool,
    /// Values get an unweighted rms norm per head.
    pub v_norm: bool,
    /// No `attn_v`: values are the key projection before its norm.
    pub v_from_k: bool,
    /// Keys a query sees, itself included; none for full attention.
    pub window: Option<usize>,
    pub scale: f32,
    /// Sparse attention: a small indexer scores pooled key blocks and the
    /// query attends only to the best blocks and its own unfinished block.
    pub indexer: Option<Indexer>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Indexer {
    pub heads: usize,
    pub dim: usize,
    /// Cells a query attends to through picked blocks.
    pub budget: usize,
    /// Cells per pooled block.
    pub block: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNet {
    pub conv_kernel: usize,
    pub k_heads: usize,
    pub k_dim: usize,
    pub v_heads: usize,
    pub v_dim: usize,
    /// Activation of the gate on the normed output.
    pub out_gate: Gate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    Silu,
    Sigmoid,
}

impl DeltaNet {
    pub fn channels(&self) -> usize {
        2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    GeluTanh,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Ffn {
    /// `down(act(gate x) * up x)`.
    Glu { ffn: usize, act: Act },
    /// Top-k routed experts, each a glu of width `ffn`, mixed by their
    /// renormalized router weights.
    Moe {
        experts: usize,
        top_k: usize,
        ffn: usize,
        act: Act,
        /// Width of an always-on shared expert scaled by its own sigmoid gate.
        shared: Option<usize>,
    },
}

impl Ffn {
    pub fn experts(&self) -> usize {
        match self {
            Ffn::Moe { experts, .. } => *experts,
            Ffn::Glu { .. } => 0,
        }
    }

    pub fn width(&self) -> usize {
        match self {
            Ffn::Glu { ffn, .. } | Ffn::Moe { ffn, .. } => *ffn,
        }
    }
}

/// Block tensor names of the norms before the mixer and the FFN, and of
/// the norms on their outputs when the arch has them.
#[derive(Debug, Clone, PartialEq)]
pub struct Norms {
    pub mixer: &'static str,
    pub ffn: &'static str,
    pub post_mixer: Option<&'static str>,
    pub post_ffn: Option<&'static str>,
}

impl Norms {
    pub const fn pre(mixer: &'static str, ffn: &'static str) -> Self {
        Self {
            mixer,
            ffn,
            post_mixer: None,
            post_ffn: None,
        }
    }
}

impl ArchSpec {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        match g.architecture().unwrap_or_default() {
            "qwen35" => qwen35::spec(g),
            "qwen3" => qwen3::spec(g),
            "qwen3moe" => qwen3moe::spec(g),
            "qwen4exp" => qwen4::spec(g),
            "gemma4" => gemma4::spec(g),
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

    /// Floats per row of the residual: every hyper-connection stream.
    pub fn residual(&self) -> usize {
        self.hidden * self.hyper.as_ref().map_or(1, |h| h.streams)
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

    /// Per-layer integers: an array, or one value for every layer.
    pub fn ints(&self, key: &str, layers: usize) -> Result<Vec<usize>, ModelError> {
        let v = self.g.arch_get(key).ok_or_else(|| self.missing(key))?;
        let wide = |x: i64| usize::try_from(x).map_err(|_| self.missing(key));
        match v.as_array() {
            Some(Array::I32(a)) => a.iter().map(|&x| wide(x.into())).collect(),
            Some(Array::U32(a)) => a.iter().map(|&x| wide(x.into())).collect(),
            Some(_) => Err(self.missing(key)),
            None => Ok(vec![self.int(key)?; layers]),
        }
    }

    pub fn u64s(&self, key: &str) -> Result<Vec<u64>, ModelError> {
        match self.g.arch_get(key).and_then(Value::as_array) {
            Some(Array::U64(a)) => Ok(a.clone()),
            Some(Array::U32(a)) => Ok(a.iter().map(|&x| u64::from(x)).collect()),
            Some(Array::I64(a)) => a
                .iter()
                .map(|&x| u64::try_from(x).map_err(|_| self.missing(key)))
                .collect(),
            _ => Err(self.missing(key)),
        }
    }

    pub fn bools(&self, key: &str) -> Result<Vec<bool>, ModelError> {
        match self.g.arch_get(key).and_then(Value::as_array) {
            Some(Array::Bool(a)) => Ok(a.clone()),
            _ => Err(self.missing(key)),
        }
    }

    pub fn has(&self, tensor: &str) -> bool {
        self.g.tensor(tensor).is_some()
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
