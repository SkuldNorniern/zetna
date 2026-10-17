mod hybrid;

use std::thread;

use crate::gguf::GgufFile;
use crate::model::{DenseConfig, ModelError};
use crate::quant::dequantize;

pub use hybrid::HybridCpuModel;

struct Block {
    attn_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub struct CpuModel {
    pub cfg: DenseConfig,
    embed: Vec<f32>,
    blocks: Vec<Block>,
    out_norm: Vec<f32>,
    output: Vec<f32>,
    pos: usize,
}

fn tensor(g: &GgufFile, name: &str, dims: &[usize]) -> Result<Vec<f32>, ModelError> {
    let expected: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
    let bad = || ModelError::Tensor {
        name: name.to_string(),
        expected: expected.clone(),
    };
    let t = g.tensor(name).ok_or_else(bad)?;
    let mut shape = t.dims.clone();
    while shape.len() > 1 && shape.last() == Some(&1) {
        shape.pop();
    }
    if shape != expected {
        return Err(bad());
    }
    let mut raw = vec![0u8; t.size as usize];
    g.read_tensor(t, &mut raw)?;
    let mut out = vec![0f32; t.elements() as usize];
    dequantize(t.ty, &raw, &mut out)?;
    Ok(out)
}

impl CpuModel {
    pub fn load(g: &GgufFile) -> Result<Self, ModelError> {
        let cfg = DenseConfig::from_gguf(g)?;
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let (qd, kvd) = (cfg.heads * d, cfg.kv_heads * d);
        let mut blocks = Vec::with_capacity(cfg.blocks);
        for i in 0..cfg.blocks {
            let t = |name: &str, dims: &[usize]| tensor(g, &format!("blk.{i}.{name}.weight"), dims);
            blocks.push(Block {
                attn_norm: t("attn_norm", &[h])?,
                q: t("attn_q", &[h, qd])?,
                k: t("attn_k", &[h, kvd])?,
                v: t("attn_v", &[h, kvd])?,
                o: t("attn_output", &[qd, h])?,
                q_norm: t("attn_q_norm", &[d])?,
                k_norm: t("attn_k_norm", &[d])?,
                ffn_norm: t("ffn_norm", &[h])?,
                gate: t("ffn_gate", &[h, cfg.ffn])?,
                up: t("ffn_up", &[h, cfg.ffn])?,
                down: t("ffn_down", &[cfg.ffn, h])?,
                keys: Vec::new(),
                values: Vec::new(),
            });
        }
        let embed = tensor(g, "token_embd.weight", &[h, cfg.vocab])?;
        let output = match g.tensor("output.weight") {
            Some(_) => tensor(g, "output.weight", &[h, cfg.vocab])?,
            None => embed.clone(),
        };
        Ok(Self {
            out_norm: tensor(g, "output_norm.weight", &[h])?,
            embed,
            blocks,
            output,
            cfg,
            pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for b in &mut self.blocks {
            b.keys.clear();
            b.values.clear();
        }
    }

    pub fn step(&mut self, token: u32) -> Vec<f32> {
        let c = &self.cfg;
        let (h, d) = (c.hidden, c.head_dim);
        let group = c.heads / c.kv_heads;
        let start = token as usize * h;
        let mut x = self.embed[start..start + h].to_vec();
        let mut normed = vec![0f32; h];
        for b in &mut self.blocks {
            rms_norm(&x, &b.attn_norm, c.norm_eps, &mut normed);
            let mut q = matvec(&b.q, &normed);
            let mut k = matvec(&b.k, &normed);
            let v = matvec(&b.v, &normed);
            for head in q.chunks_exact_mut(d) {
                rms_norm_in_place(head, &b.q_norm, c.norm_eps);
                rope(head, self.pos, c.rope_base);
            }
            for head in k.chunks_exact_mut(d) {
                rms_norm_in_place(head, &b.k_norm, c.norm_eps);
                rope(head, self.pos, c.rope_base);
            }
            b.keys.extend(&k);
            b.values.extend(&v);

            let len = self.pos + 1;
            let kvd = c.kv_heads * d;
            let scale = 1.0 / (d as f32).sqrt();
            let mut attn = vec![0f32; c.heads * d];
            for (hq, out) in attn.chunks_exact_mut(d).enumerate() {
                let kv = hq / group;
                let qh = &q[hq * d..hq * d + d];
                let mut scores: Vec<f32> = (0..len)
                    .map(|t| {
                        let kt = &b.keys[t * kvd + kv * d..t * kvd + kv * d + d];
                        dot(qh, kt) * scale
                    })
                    .collect();
                softmax(&mut scores);
                for (t, p) in scores.iter().enumerate() {
                    let vt = &b.values[t * kvd + kv * d..t * kvd + kv * d + d];
                    for (o, v) in out.iter_mut().zip(vt) {
                        *o += p * v;
                    }
                }
            }
            for (x, y) in x.iter_mut().zip(matvec(&b.o, &attn)) {
                *x += y;
            }

            rms_norm(&x, &b.ffn_norm, c.norm_eps, &mut normed);
            let gate = matvec(&b.gate, &normed);
            let up = matvec(&b.up, &normed);
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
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

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    let n = x.len();
    let rows = w.len() / n;
    let mut out = vec![0f32; rows];
    let threads = thread::available_parallelism().map_or(1, |t| t.get());
    let per = rows.div_ceil(threads).max(64);
    thread::scope(|s| {
        for (i, chunk) in out.chunks_mut(per).enumerate() {
            let w = &w[i * per * n..];
            s.spawn(move || {
                for (r, o) in chunk.iter_mut().enumerate() {
                    *o = dot(&w[r * n..r * n + n], x);
                }
            });
        }
    });
    out
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * inv * w;
    }
}

fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    let src = x.to_vec();
    rms_norm(&src, weight, eps, x);
}

fn rope(x: &mut [f32], pos: usize, base: f32) {
    let half = x.len() / 2;
    for i in 0..half {
        let theta = pos as f32 * base.powf(-2.0 * i as f32 / x.len() as f32);
        let (sin, cos) = theta.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
    }
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    let log_sum = max + sum.ln();
    logits.iter().map(|v| v - log_sum).collect()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::{env, fs};

    use super::*;

    fn argmax(x: &[f32]) -> u32 {
        (0..x.len())
            .max_by(|&a, &b| x[a].total_cmp(&x[b]))
            .unwrap_or(0) as u32
    }

    #[test]
    fn matches_llama_cpp_on_qwen3() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let path = PathBuf::from(home)
            .join(".lmstudio/models/lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf");
        if !path.exists() {
            return;
        }
        let mut model = CpuModel::load(&GgufFile::open(&path).unwrap()).unwrap();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference");
        let fixture = fs::read_to_string(dir.join("qwen3-0.6b.txt")).unwrap();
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
                    (logp[id] - want).abs() < 0.3,
                    "token {id}: {} vs {want}",
                    logp[id]
                );
            }
            // llama.cpp rounds activations to 8 bits, so near ties may flip
            for &want in &greedy {
                let next = argmax(&logits);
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
