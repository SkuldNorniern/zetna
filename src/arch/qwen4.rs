use super::{
    Act, ArchSpec, Attention, DeltaNet, Ffn, Gate, Hyper, Indexer, LayerSpec, Meta, Mixer, Norms,
    Ple,
};
use crate::gguf::{Array, GgufFile, Value};
use crate::model::ModelError;

/// Qwen4 (`qwen4exp`): the qwen35 hybrid of gated delta-net and gated
/// attention blocks, with hyper-connection residual streams, routed experts
/// plus a gated shared expert, a block-sparse indexer on the attention
/// blocks and hashed n-gram embeddings feeding one early block.
pub fn spec(g: &GgufFile) -> Result<ArchSpec, ModelError> {
    let m = Meta::new(g);
    let nextn = m.int("nextn_predict_layers").unwrap_or(0);
    let all = m.int("block_count")?;
    let blocks = all - nextn;
    let recurrent = match m.bools("attention.recurrent_layers") {
        Ok(r) => r,
        Err(e) => {
            let interval = m.int("full_attention_interval").map_err(|_| e)?;
            (0..all)
                .map(|i| !(i + 1).is_multiple_of(interval))
                .collect()
        }
    };
    let ratios = m.ints("attention.compress_ratios", all)?;
    let head_dim = m.int("attention.key_length")?;
    let v_heads = m.int("ssm.time_step_rank")?;
    let indexer = Indexer {
        heads: m.int("attention.indexer.head_count")?,
        dim: m.int("attention.indexer.key_length")?,
        budget: m.int("attention.indexer.top_k")?,
        block: 0,
    };
    let attention = |i: usize| {
        let block = ratios.get(i).copied().unwrap_or(0);
        Ok::<_, ModelError>(Mixer::Attention(Attention {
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
            indexer: (block > 1).then(|| Indexer {
                block,
                ..indexer.clone()
            }),
        }))
    };
    let delta = Mixer::DeltaNet(DeltaNet {
        conv_kernel: m.int("ssm.conv_kernel")?,
        k_heads: m.int("ssm.group_count")?,
        k_dim: m.int("ssm.state_size")?,
        v_heads,
        v_dim: m.int("ssm.inner_size")? / v_heads,
        out_gate: Gate::Sigmoid,
    });
    let shared = m.int("expert_shared_feed_forward_length").ok();
    let (experts, top_k) = (m.int("expert_count")?, m.int("expert_used_count")?);
    super::check_moe("qwen4exp", experts, top_k)?;
    let layer = |mixer: Mixer| LayerSpec {
        mixer,
        ffn: Ffn::Moe {
            experts,
            top_k,
            ffn: m.int("expert_feed_forward_length").unwrap_or(0),
            act: Act::Silu,
            shared,
        },
        norms: Norms::pre("hc_attn_norm", "hc_ffn_norm"),
        out_scale: false,
    };
    let layers = (0..blocks)
        .map(|i| match recurrent.get(i).copied().unwrap_or(true) {
            true => Ok(layer(delta.clone())),
            false => attention(i).map(layer),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mtp = match nextn {
        0 => None,
        _ => Some(layer(attention(blocks)?)),
    };
    Ok(ArchSpec {
        arch: "qwen4exp".into(),
        hidden: m.int("embedding_length")?,
        vocab: m.vocab()?,
        context: m.int("context_length")?,
        norm_eps: m.float("attention.layer_norm_rms_epsilon")?,
        embed_scale: 1.0,
        softcap: None,
        layers,
        mtp,
        hyper: Some(Hyper {
            streams: m.int("hyper_connection.count")?,
            rank: m.int("hyper_connection.low_rank")?,
        }),
        ple: ple(g, &m, blocks)?,
    })
}

fn ple(g: &GgufFile, m: &Meta<'_>, blocks: usize) -> Result<Option<Ple>, ModelError> {
    let layers = match g.arch_get("ple.layers").and_then(Value::as_array) {
        Some(Array::I32(a)) => a.clone(),
        Some(Array::U32(a)) => a.iter().map(|&x| x as i32).collect(),
        _ => return Ok(None),
    };
    let bad = |what: &str| ModelError::UnsupportedArchitecture(format!("qwen4exp {what}"));
    let [layer] = layers[..] else {
        return Err(bad("with more than one n-gram embedding layer"));
    };
    let layer = usize::try_from(layer)
        .ok()
        .filter(|&l| l < blocks)
        .ok_or_else(|| bad("n-gram embedding layer out of range"))?;
    let p = Ple {
        layer,
        ngram: m.int("ple.ngram_size")?,
        per_ngram: m.int("ple.heads_per_ngram")?,
        kernel: m.int("ple.conv_kernel")?,
        dim: m.int("embedding_length_per_layer_input")?,
        eos: m.int("ple.eos_token_id")? as u32,
        image: m.int("ple.image_token_id").unwrap_or(0) as u32,
        multipliers: m.u64s("ple.layer_multipliers")?,
        offsets: m.u64s("ple.head_offsets")?,
        sizes: m.u64s("ple.head_vocab_sizes")?,
    };
    let heads = p.heads();
    if p.kernel != 4 || p.ngram != 3 {
        return Err(bad("n-gram conv other than four taps three apart"));
    }
    if p.ngram < 2
        || heads == 0
        || p.multipliers.len() < p.ngram
        || p.offsets.len() < heads
        || p.sizes.len() < heads
        || p.sizes[..heads].contains(&0)
    {
        return Err(bad("n-gram embedding metadata"));
    }
    let rows = g
        .tensor("per_layer_token_embd.weight")
        .and_then(|t| t.dims.get(1).copied())
        .unwrap_or(0);
    if (0..heads).any(|h| p.offsets[h].saturating_add(p.sizes[h]) > rows) {
        return Err(bad("n-gram table smaller than its head ranges"));
    }
    Ok(Some(p))
}
