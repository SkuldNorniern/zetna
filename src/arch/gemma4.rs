use super::{Act, ArchSpec, Attention, Ffn, LayerSpec, Meta, Mixer, Norms};
use crate::gguf::GgufFile;
use crate::model::ModelError;

/// Sliding-window attention layers with a full-attention layer every few,
/// sandwich norms, gelu FFN, scaled embeddings and a soft-capped output.
pub fn spec(g: &GgufFile) -> Result<ArchSpec, ModelError> {
    let m = Meta::new(g);
    let blocks = m.int("block_count")?;
    let hidden = m.int("embedding_length")?;
    let heads = m.int("attention.head_count")?;
    let kv_heads = m.ints("attention.head_count_kv", blocks)?;
    let swa = m.bools("attention.sliding_window_pattern")?;
    let window = m.int("attention.sliding_window")?;
    let ffn = m.int("feed_forward_length")?;
    let layers = (0..blocks)
        .map(|i| -> Result<LayerSpec, ModelError> {
            let local = swa.get(i).copied().unwrap_or(false);
            let pick = |key: &str| {
                if local {
                    format!("{key}_swa")
                } else {
                    key.to_string()
                }
            };
            Ok(LayerSpec {
                mixer: Mixer::Attention(Attention {
                    heads,
                    kv_heads: kv_heads[i],
                    head_dim: m.int(&pick("attention.key_length"))?,
                    rope_dims: m.int(&pick("rope.dimension_count"))?,
                    rope_base: m.float(&pick("rope.freq_base"))?,
                    rope_factors: !local && m.has("rope_freqs.weight"),
                    gate: false,
                    v_norm: true,
                    v_from_k: !m.has(&format!("blk.{i}.attn_v.weight")),
                    window: local.then_some(window),
                    scale: 1.0,
                    indexer: None,
                }),
                ffn: Ffn::Glu {
                    ffn,
                    act: Act::GeluTanh,
                },
                norms: Norms {
                    mixer: "attn_norm",
                    ffn: "ffn_norm",
                    post_mixer: Some("post_attention_norm"),
                    post_ffn: Some("post_ffw_norm"),
                },
                out_scale: m.has(&format!("blk.{i}.layer_output_scale.weight")),
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(ArchSpec {
        arch: "gemma4".into(),
        hidden,
        vocab: m.vocab()?,
        context: m.int("context_length")?,
        norm_eps: m.float("attention.layer_norm_rms_epsilon")?,
        embed_scale: (hidden as f32).sqrt(),
        softcap: m.float("final_logit_softcapping").ok(),
        layers,
        mtp: None,
        hyper: None,
        ple: None,
    })
}
