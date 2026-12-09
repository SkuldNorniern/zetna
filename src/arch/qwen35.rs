use super::{Act, ArchSpec, Attention, DeltaNet, Ffn, Gate, LayerSpec, Meta, Mixer, Norms};
use crate::gguf::GgufFile;
use crate::model::ModelError;

/// Gated delta-net blocks with a gated full-attention block every
/// `full_attention_interval` blocks, and an optional MTP block after them.
pub fn spec(g: &GgufFile) -> Result<ArchSpec, ModelError> {
    let m = Meta::new(g);
    let head_dim = m.int("attention.key_length")?;
    let attention = Mixer::Attention(Attention {
        heads: m.int("attention.head_count")?,
        kv_heads: m.int("attention.head_count_kv")?,
        head_dim,
        rope_dims: m.int("rope.dimension_count")?,
        rope_base: m.float("rope.freq_base")?,
        rope_factors: false,
        gate: true,
        v_norm: false,
        v_from_k: false,
        window: None,
        scale: 1.0 / (head_dim as f32).sqrt(),
        indexer: None,
    });
    let v_heads = m.int("ssm.time_step_rank")?;
    let delta = Mixer::DeltaNet(DeltaNet {
        conv_kernel: m.int("ssm.conv_kernel")?,
        k_heads: m.int("ssm.group_count")?,
        k_dim: m.int("ssm.state_size")?,
        v_heads,
        v_dim: m.int("ssm.inner_size")? / v_heads,
        out_gate: Gate::Silu,
    });
    let layer = |mixer: &Mixer| LayerSpec {
        mixer: mixer.clone(),
        ffn: Ffn::Glu {
            ffn: m.int("feed_forward_length").unwrap_or(0),
            act: Act::Silu,
        },
        norms: Norms::pre("attn_norm", "post_attention_norm"),
        out_scale: false,
    };
    let nextn = m.int("nextn_predict_layers").unwrap_or(0);
    let blocks = m.int("block_count")? - nextn;
    let interval = m.int("full_attention_interval")?;
    let layers = (0..blocks)
        .map(|i| {
            layer(if (i + 1).is_multiple_of(interval) {
                &attention
            } else {
                &delta
            })
        })
        .collect();
    Ok(ArchSpec {
        arch: "qwen35".into(),
        hidden: m.int("embedding_length")?,
        vocab: m.vocab()?,
        context: m.int("context_length")?,
        norm_eps: m.float("attention.layer_norm_rms_epsilon")?,
        embed_scale: 1.0,
        softcap: None,
        layers,
        mtp: (nextn > 0).then(|| layer(&attention)),
        hyper: None,
        ple: None,
    })
}
