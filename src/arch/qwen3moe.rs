use super::{Act, ArchSpec, Attention, Ffn, LayerSpec, Meta, Mixer, Norms};
use crate::gguf::GgufFile;
use crate::model::ModelError;

/// Experts per MoE layer the gpu router is built for.
pub const EXPERTS: usize = 128;
/// Largest `expert_used_count` the gpu router is built for.
pub const TOP_K: usize = 8;

pub fn spec(g: &GgufFile) -> Result<ArchSpec, ModelError> {
    let m = Meta::new(g);
    let hidden = m.int("embedding_length")?;
    let heads = m.int("attention.head_count")?;
    let head_dim = m.int("attention.key_length")?;
    let experts = m.int("expert_count")?;
    let top_k = m.int("expert_used_count")?;
    if experts != EXPERTS || top_k > TOP_K {
        return Err(ModelError::UnsupportedArchitecture(format!(
            "qwen3moe with {experts} experts, {top_k} used"
        )));
    }
    let layer = LayerSpec {
        mixer: Mixer::Attention(Attention {
            heads,
            kv_heads: m.int("attention.head_count_kv")?,
            head_dim,
            rope_dims: head_dim,
            rope_base: m.float("rope.freq_base")?,
            rope_factors: false,
            gate: false,
            v_norm: false,
            v_from_k: false,
            window: None,
            scale: 1.0 / (head_dim as f32).sqrt(),
            indexer: None,
        }),
        ffn: Ffn::Moe {
            experts,
            top_k,
            ffn: m.int("expert_feed_forward_length")?,
            act: Act::Silu,
            shared: None,
        },
        norms: Norms::pre("attn_norm", "ffn_norm"),
        out_scale: false,
    };
    Ok(ArchSpec {
        arch: "qwen3moe".into(),
        hidden,
        vocab: m.vocab()?,
        context: m.int("context_length")?,
        norm_eps: m.float("attention.layer_norm_rms_epsilon")?,
        embed_scale: 1.0,
        softcap: None,
        layers: vec![layer; m.int("block_count")?],
        mtp: None,
        hyper: None,
        ple: None,
    })
}
