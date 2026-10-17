use crate::gguf::GgufFile;
use crate::model::{HybridConfig, ModelError};

use super::{dot, matvec, rms_norm, rms_norm_in_place, softmax, tensor};

struct Attention {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

struct DeltaNet {
    qkv: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    a: Vec<f32>,
    dt: Vec<f32>,
    conv: Vec<f32>,
    norm: Vec<f32>,
    out: Vec<f32>,
    history: Vec<f32>,
    state: Vec<f32>,
}

enum Mixer {
    Attention(Attention),
    DeltaNet(DeltaNet),
}

struct Block {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

pub struct HybridCpuModel {
    pub cfg: HybridConfig,
    embed: Vec<f32>,
    blocks: Vec<Block>,
    out_norm: Vec<f32>,
    output: Vec<f32>,
    pos: usize,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn l2_norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x {
        *v *= inv;
    }
}

fn rope_partial(x: &mut [f32], dims: usize, pos: usize, base: f32) {
    let half = dims / 2;
    for i in 0..half {
        let theta = pos as f32 * base.powf(-2.0 * i as f32 / dims as f32);
        let (sin, cos) = theta.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
    }
}

impl HybridCpuModel {
    pub fn load(g: &GgufFile) -> Result<Self, ModelError> {
        let c = HybridConfig::from_gguf(g)?;
        let h = c.hidden;
        let mut blocks = Vec::with_capacity(c.blocks);
        for i in 0..c.blocks {
            let t = |name: &str, dims: &[usize]| tensor(g, &format!("blk.{i}.{name}"), dims);
            let mixer = if c.is_attention(i) {
                let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
                Mixer::Attention(Attention {
                    q: t("attn_q.weight", &[h, 2 * qd])?,
                    k: t("attn_k.weight", &[h, kvd])?,
                    v: t("attn_v.weight", &[h, kvd])?,
                    o: t("attn_output.weight", &[qd, h])?,
                    q_norm: t("attn_q_norm.weight", &[c.head_dim])?,
                    k_norm: t("attn_k_norm.weight", &[c.head_dim])?,
                    keys: Vec::new(),
                    values: Vec::new(),
                })
            } else {
                let kd = c.k_heads * c.k_dim;
                let vd = c.v_heads * c.v_dim;
                let channels = 2 * kd + vd;
                Mixer::DeltaNet(DeltaNet {
                    qkv: t("attn_qkv.weight", &[h, channels])?,
                    z: t("attn_gate.weight", &[h, vd])?,
                    alpha: t("ssm_alpha.weight", &[h, c.v_heads])?,
                    beta: t("ssm_beta.weight", &[h, c.v_heads])?,
                    a: t("ssm_a", &[c.v_heads])?,
                    dt: t("ssm_dt.bias", &[c.v_heads])?,
                    conv: t("ssm_conv1d.weight", &[c.conv_kernel, channels])?,
                    norm: t("ssm_norm.weight", &[c.v_dim])?,
                    out: t("ssm_out.weight", &[vd, h])?,
                    history: vec![0.0; (c.conv_kernel - 1) * channels],
                    state: vec![0.0; c.v_heads * c.v_dim * c.k_dim],
                })
            };
            blocks.push(Block {
                attn_norm: t("attn_norm.weight", &[h])?,
                post_norm: t("post_attention_norm.weight", &[h])?,
                mixer,
                gate: t("ffn_gate.weight", &[h, c.ffn])?,
                up: t("ffn_up.weight", &[h, c.ffn])?,
                down: t("ffn_down.weight", &[c.ffn, h])?,
            });
        }
        let embed = tensor(g, "token_embd.weight", &[h, c.vocab])?;
        let output = match g.tensor("output.weight") {
            Some(_) => tensor(g, "output.weight", &[h, c.vocab])?,
            None => embed.clone(),
        };
        Ok(Self {
            out_norm: tensor(g, "output_norm.weight", &[h])?,
            embed,
            blocks,
            output,
            cfg: c,
            pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for b in &mut self.blocks {
            match &mut b.mixer {
                Mixer::Attention(a) => {
                    a.keys.clear();
                    a.values.clear();
                }
                Mixer::DeltaNet(n) => {
                    n.history.fill(0.0);
                    n.state.fill(0.0);
                }
            }
        }
    }

    pub fn step(&mut self, token: u32) -> Vec<f32> {
        let c = self.cfg.clone();
        let h = c.hidden;
        let start = token as usize * h;
        let mut x = self.embed[start..start + h].to_vec();
        let mut normed = vec![0f32; h];
        for b in &mut self.blocks {
            rms_norm(&x, &b.attn_norm, c.norm_eps, &mut normed);
            let y = match &mut b.mixer {
                Mixer::Attention(a) => attention(a, &c, &normed, self.pos),
                Mixer::DeltaNet(n) => delta_net(n, &c, &normed),
            };
            for (x, y) in x.iter_mut().zip(y) {
                *x += y;
            }
            rms_norm(&x, &b.post_norm, c.norm_eps, &mut normed);
            let gate = matvec(&b.gate, &normed);
            let up = matvec(&b.up, &normed);
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| g * sigmoid(*g) * u)
                .collect();
            for (x, y) in x.iter_mut().zip(matvec(&b.down, &act)) {
                *x += y;
            }
        }
        self.pos += 1;
        rms_norm(&x, &self.out_norm, c.norm_eps, &mut normed);
        matvec(&self.output, &normed)
    }
}

fn attention(a: &mut Attention, c: &HybridConfig, x: &[f32], pos: usize) -> Vec<f32> {
    let d = c.head_dim;
    let qg = matvec(&a.q, x);
    let mut k = matvec(&a.k, x);
    let v = matvec(&a.v, x);
    let mut q = vec![0f32; c.heads * d];
    let mut gate = vec![0f32; c.heads * d];
    for hq in 0..c.heads {
        q[hq * d..hq * d + d].copy_from_slice(&qg[hq * 2 * d..hq * 2 * d + d]);
        gate[hq * d..hq * d + d].copy_from_slice(&qg[hq * 2 * d + d..hq * 2 * d + 2 * d]);
    }
    for head in q.chunks_exact_mut(d) {
        rms_norm_in_place(head, &a.q_norm, c.norm_eps);
        rope_partial(head, c.rope_dims, pos, c.rope_base);
    }
    for head in k.chunks_exact_mut(d) {
        rms_norm_in_place(head, &a.k_norm, c.norm_eps);
        rope_partial(head, c.rope_dims, pos, c.rope_base);
    }
    a.keys.extend(&k);
    a.values.extend(&v);
    let kvd = c.kv_heads * d;
    let group = c.heads / c.kv_heads;
    let scale = 1.0 / (d as f32).sqrt();
    let len = pos + 1;
    let mut out = vec![0f32; c.heads * d];
    for (hq, o) in out.chunks_exact_mut(d).enumerate() {
        let kv = hq / group;
        let qh = &q[hq * d..hq * d + d];
        let mut scores: Vec<f32> = (0..len)
            .map(|t| dot(qh, &a.keys[t * kvd + kv * d..t * kvd + kv * d + d]) * scale)
            .collect();
        softmax(&mut scores);
        for (t, p) in scores.iter().enumerate() {
            for (o, v) in o
                .iter_mut()
                .zip(&a.values[t * kvd + kv * d..t * kvd + kv * d + d])
            {
                *o += p * v;
            }
        }
        for (o, g) in o.iter_mut().zip(&gate[hq * d..hq * d + d]) {
            *o *= sigmoid(*g);
        }
    }
    matvec(&a.o, &out)
}

fn delta_net(n: &mut DeltaNet, c: &HybridConfig, x: &[f32]) -> Vec<f32> {
    let (kd, vd) = (c.k_heads * c.k_dim, c.v_heads * c.v_dim);
    let channels = 2 * kd + vd;
    let taps = c.conv_kernel;
    let mixed = matvec(&n.qkv, x);
    let z = matvec(&n.z, x);
    let beta: Vec<f32> = matvec(&n.beta, x).into_iter().map(sigmoid).collect();
    let decay: Vec<f32> = matvec(&n.alpha, x)
        .iter()
        .zip(&n.dt)
        .zip(&n.a)
        .map(|((al, dt), a)| (softplus(al + dt) * a).exp())
        .collect();

    let mut conv = vec![0f32; channels];
    for (ch, out) in conv.iter_mut().enumerate() {
        let w = &n.conv[ch * taps..ch * taps + taps];
        let mut s = w[taps - 1] * mixed[ch];
        for (k, wk) in w[..taps - 1].iter().enumerate() {
            s += wk * n.history[k * channels + ch];
        }
        *out = s * sigmoid(s);
    }
    n.history.copy_within(channels.., 0);
    let last = (taps - 2) * channels;
    n.history[last..last + channels].copy_from_slice(&mixed);

    let (q, rest) = conv.split_at_mut(kd);
    let (k, v) = rest.split_at_mut(kd);
    let qscale = 1.0 / (c.k_dim as f32).sqrt();
    for head in q.chunks_exact_mut(c.k_dim) {
        l2_norm(head, c.norm_eps);
        head.iter_mut().for_each(|v| *v *= qscale);
    }
    for head in k.chunks_exact_mut(c.k_dim) {
        l2_norm(head, c.norm_eps);
    }

    let mut o = vec![0f32; vd];
    let kk = c.k_dim;
    for j in 0..c.v_heads {
        let kh = j % c.k_heads;
        let (qh, khv) = (&q[kh * kk..kh * kk + kk], &k[kh * kk..kh * kk + kk]);
        let vh = &v[j * c.v_dim..j * c.v_dim + c.v_dim];
        let s = &mut n.state[j * c.v_dim * kk..(j + 1) * c.v_dim * kk];
        for (bi, row) in s.chunks_exact_mut(kk).enumerate() {
            row.iter_mut().for_each(|e| *e *= decay[j]);
            let d = (vh[bi] - dot(row, khv)) * beta[j];
            for (e, ka) in row.iter_mut().zip(khv) {
                *e += ka * d;
            }
            o[j * c.v_dim + bi] = dot(row, qh);
        }
    }
    for (j, head) in o.chunks_exact_mut(c.v_dim).enumerate() {
        rms_norm_in_place(head, &n.norm, c.norm_eps);
        for (e, zv) in head.iter_mut().zip(&z[j * c.v_dim..(j + 1) * c.v_dim]) {
            *e *= zv * sigmoid(*zv);
        }
    }
    matvec(&n.out, &o)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::{env, fs};

    use super::*;
    use crate::reference::log_softmax;

    #[test]
    fn matches_llama_cpp_on_qwen35() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let path = PathBuf::from(home)
            .join(".lmstudio/models/lmstudio-community/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf");
        if !path.exists() {
            return;
        }
        let mut model = HybridCpuModel::load(&GgufFile::open(&path).unwrap()).unwrap();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference");
        let fixture = fs::read_to_string(dir.join("qwen3.5-0.8b.txt")).unwrap();
        let mut lines = fixture.lines();
        while let (Some(prompt), Some(greedy), Some(top)) =
            (lines.next(), lines.next(), lines.next())
        {
            let ids = |l: &str| -> Vec<u32> {
                l.split_whitespace()
                    .skip(1)
                    .map(|t| t.parse().unwrap())
                    .collect()
            };
            let (prompt, greedy) = (ids(prompt), ids(greedy));
            model.reset();
            let mut logits = Vec::new();
            for &t in &prompt {
                logits = model.step(t);
            }
            let logp = log_softmax(&logits);
            for pair in top.split_whitespace().skip(1) {
                let (id, want) = pair.split_once(':').unwrap();
                let (id, want): (usize, f32) = (id.parse().unwrap(), want.parse().unwrap());
                assert!(
                    (logp[id] - want).abs() < 0.4,
                    "token {id}: {} vs {want}",
                    logp[id]
                );
            }
            for &want in &greedy {
                let next = (0..logits.len())
                    .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                    .unwrap() as u32;
                if next != want {
                    let gap = logits[next as usize] - logits[want as usize];
                    assert!(gap < 0.5, "picked {next} over {want} by {gap}");
                    break;
                }
                logits = model.step(next);
            }
        }
    }
}
