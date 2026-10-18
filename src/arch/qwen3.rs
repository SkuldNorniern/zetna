use super::{ArchSpec, Attention, Ffn, LayerSpec, Meta, Mixer, Norms};
use crate::gguf::GgufFile;
use crate::model::ModelError;

pub fn spec(g: &GgufFile) -> Result<ArchSpec, ModelError> {
    let m = Meta::new(g);
    let hidden = m.int("embedding_length")?;
    let heads = m.int("attention.head_count")?;
    let head_dim = m.int("attention.key_length").unwrap_or(hidden / heads);
    let layer = LayerSpec {
        mixer: Mixer::Attention(Attention {
            heads,
            kv_heads: m.int("attention.head_count_kv")?,
            head_dim,
            rope_dims: head_dim,
            rope_base: m.float("rope.freq_base")?,
            gate: false,
            scale: 1.0 / (head_dim as f32).sqrt(),
        }),
        ffn: Ffn::SwiGlu {
            ffn: m.int("feed_forward_length")?,
        },
        norms: Norms {
            mixer: "attn_norm",
            ffn: "ffn_norm",
        },
    };
    Ok(ArchSpec {
        arch: "qwen3".into(),
        hidden,
        vocab: m.vocab()?,
        context: m.int("context_length")?,
        norm_eps: m.float("attention.layer_norm_rms_epsilon")?,
        layers: vec![layer; m.int("block_count")?],
        mtp: None,
    })
}
