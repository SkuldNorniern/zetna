use std::str;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use zengpu_hal::GpuDevice;

use llguidance::Matcher;

use crate::gguf::GgufFile;
use crate::gpu::{GpuModel, GpuModelError, HybridGpuModel};
use crate::tokenizer::{TokenKind, Tokenizer};

pub enum Model {
    Dense(Box<GpuModel>),
    Hybrid(HybridGpuModel),
}

impl Model {
    pub fn load(
        devices: &[Arc<dyn GpuDevice>],
        g: &GgufFile,
        ctx: usize,
    ) -> Result<Self, GpuModelError> {
        if g.architecture() == Some("qwen35") {
            Ok(Model::Hybrid(HybridGpuModel::load(devices, g, ctx)?))
        } else {
            Ok(Model::Dense(Box::new(GpuModel::load(
                devices[0].clone(),
                g,
                ctx,
            )?)))
        }
    }

    pub fn reset(&mut self) -> Result<(), GpuModelError> {
        match self {
            Model::Dense(m) => {
                m.reset();
                Ok(())
            }
            Model::Hybrid(m) => m.reset(),
        }
    }

    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, GpuModelError> {
        match self {
            Model::Dense(m) => m.forward(tokens),
            Model::Hybrid(m) => m.forward(tokens),
        }
    }

    pub fn forward_argmax(&mut self, tokens: &[u32]) -> Result<u32, GpuModelError> {
        match self {
            Model::Dense(m) => m.forward_argmax(tokens),
            Model::Hybrid(m) => m.forward_argmax(tokens),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Params {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub stop: Vec<String>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0x5eed,
            stop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct Outcome {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish: Finish,
}

struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn sample(logits: &[f32], p: &Params, rng: &mut Rng) -> u32 {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let k = if p.top_k == 0 {
        64
    } else {
        p.top_k.min(logits.len())
    };
    idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k);
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let max = logits[idx[0]];
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i] - max) / p.temperature).exp())
        .collect();
    let total: f32 = probs.iter().sum();
    let mut acc = 0.0;
    let mut keep = probs.len();
    for (i, pr) in probs.iter_mut().enumerate() {
        *pr /= total;
        acc += *pr;
        if acc >= p.top_p {
            keep = i + 1;
            break;
        }
    }
    let total: f32 = probs[..keep].iter().sum();
    let mut r = rng.next_f32() * total;
    for (i, pr) in probs[..keep].iter().enumerate() {
        r -= pr;
        if r <= 0.0 {
            return idx[i] as u32;
        }
    }
    idx[keep - 1] as u32
}

/// End-of-turn tokens: the model's eos and the chat-format end markers.
pub fn stop_tokens(tok: &Tokenizer) -> Vec<u32> {
    let mut ids: Vec<u32> = tok.eos.into_iter().collect();
    for text in [
        "<|im_end|>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<|eot_id|>",
    ] {
        if let Some(id) = tok.token(text)
            && tok.kind(id) == Some(TokenKind::Control)
            && !ids.contains(&id)
        {
            ids.push(id);
        }
    }
    ids
}

/// Run `prompt` and stream decoded text to `emit`, which returns false to
/// stop. The model starts from an empty context.
/// Constrains the reply after any reasoning block to a grammar.
pub struct Constraint {
    pub matcher: Matcher,
    pub after_think: bool,
}

fn pick(
    model: &mut Model,
    input: &[u32],
    p: &Params,
    rng: &mut Rng,
    matcher: Option<&mut Matcher>,
) -> Result<Option<u32>, GpuModelError> {
    let greedy = p.temperature <= 0.0;
    let Some(m) = matcher else {
        return Ok(Some(if greedy {
            model.forward_argmax(input)?
        } else {
            sample(&model.forward(input)?, p, rng)
        }));
    };
    let mut logits = model.forward(input)?;
    let Ok(mask) = m.compute_mask() else {
        return Ok(None);
    };
    for (t, l) in logits.iter_mut().enumerate() {
        if !mask.is_allowed(t as u32) {
            *l = f32::NEG_INFINITY;
        }
    }
    let next = if greedy {
        (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap_or(0) as u32
    } else {
        sample(&logits, p, rng)
    };
    if m.consume_token(next).is_err() {
        return Ok(None);
    }
    Ok(Some(next))
}

/// Run `prompt` and stream decoded text to `emit`, which returns false to
/// stop. The model starts from an empty context.
pub fn generate(
    model: &mut Model,
    tok: &Tokenizer,
    prompt: &[u32],
    p: &Params,
    mut constraint: Option<Constraint>,
    cancel: &AtomicBool,
    mut emit: impl FnMut(&str) -> bool,
) -> Result<Outcome, GpuModelError> {
    model.reset()?;
    let stops = stop_tokens(tok);
    let mut rng = Rng(p.seed | 1);
    let mut active = constraint.as_ref().is_some_and(|c| !c.after_think);
    let mut next = match pick(
        model,
        prompt,
        p,
        &mut rng,
        constraint
            .as_mut()
            .filter(|_| active)
            .map(|c| &mut c.matcher),
    )? {
        Some(t) => t,
        None => {
            return Ok(Outcome {
                text: String::new(),
                prompt_tokens: prompt.len(),
                completion_tokens: 0,
                finish: Finish::Stop,
            });
        }
    };
    let mut text = String::new();
    let mut pending = Vec::new();
    let mut sent = 0;
    let mut count = 0;
    let finish = loop {
        if cancel.load(Ordering::Relaxed) {
            break Finish::Cancelled;
        }
        if stops.contains(&next) {
            break Finish::Stop;
        }
        tok.decode_token(next, &mut pending);
        let valid = match str::from_utf8(&pending) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        text.push_str(&String::from_utf8_lossy(&pending[..valid]));
        pending.drain(..valid);
        count += 1;
        if let Some(cut) = p.stop.iter().filter_map(|s| text.find(s.as_str())).min() {
            text.truncate(cut);
            if cut > sent && !emit(&text[sent..]) {
                break Finish::Cancelled;
            }
            break Finish::Stop;
        }
        let hold = p
            .stop
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        let mut safe = text.len().saturating_sub(hold);
        while !text.is_char_boundary(safe) {
            safe -= 1;
        }
        if safe > sent {
            if !emit(&text[sent..safe]) {
                break Finish::Cancelled;
            }
            sent = safe;
        }
        if count >= p.max_tokens {
            break Finish::Length;
        }
        if constraint.is_some() && !active && text.contains("</think>") {
            active = true;
        }
        if active && constraint.as_ref().is_some_and(|c| c.matcher.is_stopped()) {
            break Finish::Stop;
        }
        next = match pick(
            model,
            &[next],
            p,
            &mut rng,
            constraint
                .as_mut()
                .filter(|_| active)
                .map(|c| &mut c.matcher),
        )? {
            Some(t) => t,
            None => break Finish::Stop,
        };
    };
    if finish != Finish::Cancelled && text.len() > sent {
        emit(&text[sent..]);
    }
    Ok(Outcome {
        text,
        prompt_tokens: prompt.len(),
        completion_tokens: count,
        finish,
    })
}
