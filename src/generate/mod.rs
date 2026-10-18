use std::str;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use zengpu_hal::GpuDevice;

use llguidance::Matcher;

use crate::gguf::GgufFile;
use crate::gpu::{CHUNK, Decoded, GpuModel, GpuModelError, HybridGpuModel};
use crate::tokenizer::{TokenKind, Tokenizer};

pub enum Model {
    Dense(Box<GpuModel>),
    Hybrid(Box<HybridGpuModel>),
}

impl Model {
    /// `seqs` concurrent sequences of `ctx` tokens sharing `kv` cache
    /// tokens (default: what fits); dense models hold one sequence.
    pub fn load(
        devices: &[Arc<dyn GpuDevice>],
        g: &GgufFile,
        ctx: usize,
        seqs: usize,
        kv: Option<usize>,
    ) -> Result<Self, GpuModelError> {
        if g.architecture() == Some("qwen35") {
            Ok(Model::Hybrid(Box::new(HybridGpuModel::load(
                devices, g, ctx, seqs, kv,
            )?)))
        } else {
            Ok(Model::Dense(Box::new(GpuModel::load(
                devices[0].clone(),
                g,
                ctx,
            )?)))
        }
    }

    pub fn seqs(&self) -> usize {
        match self {
            Model::Dense(_) => 1,
            Model::Hybrid(m) => m.seqs(),
        }
    }

    pub fn kv_tokens(&self) -> usize {
        match self {
            Model::Dense(m) => m.ctx(),
            Model::Hybrid(m) => m.kv_tokens(),
        }
    }

    pub fn free_pages(&self) -> usize {
        match self {
            Model::Dense(_) => usize::MAX,
            Model::Hybrid(m) => m.free_pages(),
        }
    }

    pub fn pages_needed(&self, seq: usize, add: usize) -> usize {
        match self {
            Model::Dense(_) => 0,
            Model::Hybrid(m) => m.pages_needed(seq, add),
        }
    }

    pub fn has_draft(&self) -> bool {
        matches!(self, Model::Hybrid(m) if m.has_draft())
    }

    /// Whether `pipeline` overlaps two groups across devices.
    pub fn can_pipeline(&self) -> bool {
        matches!(self, Model::Hybrid(m) if m.stages() == 2)
    }

    pub fn pipeline(
        &mut self,
        groups: [Vec<(usize, u32)>; 2],
        logits: bool,
        next: impl FnMut(usize, &[(usize, u32)], Decoded) -> Vec<(usize, u32)>,
    ) -> Result<(), GpuModelError> {
        match self {
            Model::Dense(_) => Ok(()),
            Model::Hybrid(m) => m.pipeline(groups, logits, next),
        }
    }

    pub fn commit(&mut self, seq: usize, kept: usize) {
        if let Model::Hybrid(m) = self {
            m.commit(seq, kept);
        }
    }

    pub fn draft(
        &mut self,
        rows: &[(usize, u32)],
        head: bool,
    ) -> Result<Vec<Option<u32>>, GpuModelError> {
        match self {
            Model::Dense(_) => Ok(vec![None; rows.len()]),
            Model::Hybrid(m) => m.draft(rows, head),
        }
    }

    pub fn resume_point(&self, seq: usize, keep: usize) -> usize {
        match self {
            Model::Dense(m) => m.pos().min(keep),
            Model::Hybrid(m) => m.resume_point(seq, keep),
        }
    }

    pub fn share_point(&self, donor: usize, limit: usize) -> Option<usize> {
        match self {
            Model::Dense(_) => None,
            Model::Hybrid(m) => m.share_point(donor, limit),
        }
    }

    pub fn share(&mut self, donor: usize, seq: usize, point: usize) -> Result<(), GpuModelError> {
        match self {
            Model::Dense(_) => Ok(()),
            Model::Hybrid(m) => m.share(donor, seq, point),
        }
    }

    pub fn rewind(&mut self, seq: usize, keep: usize) -> Result<usize, GpuModelError> {
        match self {
            Model::Dense(m) => Ok(m.rewind(keep)),
            Model::Hybrid(m) => m.rewind(seq, keep),
        }
    }

    pub fn set_marks(&mut self, seq: usize, marks: Vec<usize>) {
        if let Model::Hybrid(m) = self {
            m.set_marks(seq, marks);
        }
    }

    pub fn prefill(&mut self, seq: usize, tokens: &[u32]) -> Result<(), GpuModelError> {
        match self {
            Model::Dense(m) => m.prefill(tokens),
            Model::Hybrid(m) => m.prefill(seq, tokens),
        }
    }

    pub fn decode(
        &mut self,
        rows: &[(usize, u32)],
        logits: bool,
    ) -> Result<Decoded, GpuModelError> {
        match self {
            Model::Dense(m) => {
                let token = rows[0].1;
                if logits {
                    let l = m.forward(&[token])?;
                    Ok(Decoded {
                        next: vec![argmax(&l)],
                        logits: Some(l),
                    })
                } else {
                    Ok(Decoded {
                        next: vec![m.forward_argmax(&[token])?],
                        logits: None,
                    })
                }
            }
            Model::Hybrid(m) => m.decode(rows, logits),
        }
    }
}

fn argmax(logits: &[f32]) -> u32 {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap_or(0) as u32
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
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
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

/// Constrains the reply after any reasoning block to a grammar.
pub struct Constraint {
    pub matcher: Matcher,
    pub after_think: bool,
}

/// Sampling and text state of one reply being generated.
pub struct Reply {
    p: Params,
    constraint: Option<Constraint>,
    active: bool,
    rng: Rng,
    stops: Vec<u32>,
    thinking: bool,
    forced: Vec<u32>,
    banned: Vec<u32>,
    pub text: String,
    pending: Vec<u8>,
    sent: usize,
    pub count: usize,
    pub reasoning: usize,
    /// Drafts verified and drafts accepted.
    pub drafts: (usize, usize),
}

impl Reply {
    pub fn new(tok: &Tokenizer, p: Params, constraint: Option<Constraint>) -> Self {
        Self {
            active: constraint.as_ref().is_some_and(|c| !c.after_think),
            rng: Rng(p.seed | 1),
            stops: stop_tokens(tok),
            thinking: false,
            forced: Vec::new(),
            banned: Vec::new(),
            p,
            constraint,
            text: String::new(),
            pending: Vec::new(),
            sent: 0,
            count: 0,
            reasoning: 0,
            drafts: (0, 0),
        }
    }

    /// The prompt left a `<think>` block open.
    pub fn thinking(mut self, open: bool) -> Self {
        self.thinking = open;
        self
    }

    /// Emit these tokens as soon as the answer starts.
    pub fn force(mut self, tokens: Vec<u32>) -> Self {
        self.forced = tokens;
        self.forced.reverse();
        self
    }

    /// Never sample these tokens.
    pub fn ban(mut self, tokens: Vec<u32>) -> Self {
        self.banned = tokens;
        self
    }

    /// Byte offset where the answer after any reasoning block begins.
    fn answer_start(&self) -> Option<usize> {
        let opened = self.thinking || self.text.trim_start().starts_with("<think>");
        if !opened {
            return Some(0);
        }
        self.text.find("</think>").map(|i| i + "</think>".len())
    }

    fn matcher(&mut self) -> Option<&mut Matcher> {
        let active = self.active;
        self.constraint
            .as_mut()
            .filter(|_| active)
            .map(|c| &mut c.matcher)
    }

    /// Whether choosing the next token needs the full logits row.
    pub fn wants_logits(&self) -> bool {
        self.p.temperature > 0.0
            || !self.banned.is_empty()
            || (self.active && self.constraint.is_some())
    }

    /// Next token from the model's argmax or logits; `None` when the grammar
    /// admits nothing more.
    pub fn choose(&mut self, best: u32, logits: Option<&[f32]>) -> Option<u32> {
        if !self.forced.is_empty() && self.answer_start().is_some() {
            return self.forced.pop();
        }
        let greedy = self.p.temperature <= 0.0;
        let Some(logits) = logits else {
            return Some(best);
        };
        let banned = &self.banned;
        let mut masked: Vec<f32> = logits
            .iter()
            .enumerate()
            .map(|(t, &l)| {
                if banned.contains(&(t as u32)) {
                    f32::NEG_INFINITY
                } else {
                    l
                }
            })
            .collect();
        let Some(m) = self.matcher() else {
            return Some(if greedy {
                argmax(&masked)
            } else {
                sample(&masked, &self.p, &mut self.rng)
            });
        };
        let mask = m.compute_mask().ok()?;
        for (t, l) in masked.iter_mut().enumerate() {
            if !mask.is_allowed(t as u32) {
                *l = f32::NEG_INFINITY;
            }
        }
        let next = if greedy {
            argmax(&masked)
        } else {
            sample(&masked, &self.p, &mut self.rng)
        };
        self.matcher()?.consume_token(next).ok()?;
        Some(next)
    }

    /// Take `next` into the reply and stream what is safe to show; returns
    /// why the reply ended, or `None` when `next` should be fed back.
    pub fn accept(
        &mut self,
        tok: &Tokenizer,
        next: u32,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Option<Finish> {
        if self.stops.contains(&next) {
            return Some(Finish::Stop);
        }
        tok.decode_token(next, &mut self.pending);
        let valid = match str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        self.text
            .push_str(&String::from_utf8_lossy(&self.pending[..valid]));
        self.pending.drain(..valid);
        self.count += 1;
        if self.answer_start().is_none() {
            self.reasoning += 1;
        }
        let answer = self.answer_start();
        if let Some(cut) = answer.and_then(|a| {
            self.p
                .stop
                .iter()
                .filter_map(|s| self.text[a..].find(s.as_str()))
                .min()
                .map(|i| a + i)
        }) {
            self.text.truncate(cut);
            if cut > self.sent && !emit(&self.text[self.sent..]) {
                return Some(Finish::Cancelled);
            }
            self.sent = self.text.len();
            return Some(Finish::Stop);
        }
        let hold = self
            .p
            .stop
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        let mut safe = match answer {
            Some(a) => self.text.len().saturating_sub(hold).max(a),
            None => self.text.len(),
        };
        while !self.text.is_char_boundary(safe) {
            safe -= 1;
        }
        if safe > self.sent {
            if !emit(&self.text[self.sent..safe]) {
                return Some(Finish::Cancelled);
            }
            self.sent = safe;
        }
        if self.count >= self.p.max_tokens {
            return Some(Finish::Length);
        }
        if self.constraint.is_some() && !self.active && self.text.contains("</think>") {
            self.active = true;
        }
        if self.active
            && self
                .constraint
                .as_ref()
                .is_some_and(|c| c.matcher.is_stopped())
        {
            return Some(Finish::Stop);
        }
        None
    }

    /// Pick from `out` rows `first..` that this reply fed, its next token
    /// and then `draft`; returns how many fed rows to keep, and the next
    /// token to feed or why the reply ended.
    pub fn verify(
        &mut self,
        tok: &Tokenizer,
        out: &Decoded,
        first: usize,
        draft: Option<u32>,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> (usize, Result<u32, Finish>) {
        let vocab = out.logits.as_ref().map_or(0, |v| v.len() / out.next.len());
        let row = |k: usize| {
            out.logits
                .as_ref()
                .map(|v| &v[(first + k) * vocab..(first + k + 1) * vocab])
        };
        let Some(t1) = self.choose(out.next[first], row(0)) else {
            return (1, Err(Finish::Stop));
        };
        if let Some(f) = self.accept(tok, t1, emit) {
            return (1, Err(f));
        }
        if draft.is_some() {
            self.drafts.0 += 1;
        }
        if draft != Some(t1) {
            return (1, Ok(t1));
        }
        self.drafts.1 += 1;
        let Some(t2) = self.choose(out.next[first + 1], row(1)) else {
            return (2, Err(Finish::Stop));
        };
        match self.accept(tok, t2, emit) {
            Some(f) => (2, Err(f)),
            None => (2, Ok(t2)),
        }
    }

    /// Stream any held-back text once the reply ended.
    pub fn flush(&mut self, finish: Finish, emit: &mut dyn FnMut(&str) -> bool) {
        if finish != Finish::Cancelled && self.text.len() > self.sent {
            emit(&self.text[self.sent..]);
            self.sent = self.text.len();
        }
    }
}

/// A model with one token cache per sequence, so a prompt sharing a prefix
/// with an earlier one on the same sequence skips that prefix.
pub struct Session {
    pub model: Model,
    /// Draft with the model's MTP head and verify drafts in the next pass.
    pub speculate: bool,
    caches: Vec<Vec<u32>>,
    todo: Vec<Vec<u32>>,
    used: Vec<u64>,
    clock: u64,
}

impl Session {
    pub fn new(model: Model) -> Self {
        let n = model.seqs();
        Self {
            speculate: model.has_draft(),
            model,
            caches: vec![Vec::new(); n],
            todo: vec![Vec::new(); n],
            used: vec![0; n],
            clock: 0,
        }
    }

    pub fn seqs(&self) -> usize {
        self.caches.len()
    }

    /// Free sequence sharing the longest prefix with `prompt`, else the one
    /// idle longest.
    pub fn pick(&self, prompt: &[u32], busy: &[bool]) -> Option<usize> {
        (0..self.seqs()).filter(|&s| !busy[s]).max_by_key(|&s| {
            let common = self.caches[s]
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count();
            (common, u64::MAX - self.used[s])
        })
    }

    /// Rewind `seq` to its longest reusable prefix of `prompt` and queue the
    /// rest for prefill; returns how many prompt tokens were reused.
    pub fn admit(
        &mut self,
        tok: &Tokenizer,
        seq: usize,
        prompt: &[u32],
    ) -> Result<(usize, Option<usize>), GpuModelError> {
        self.clock += 1;
        self.used[seq] = self.clock;
        let limit = prompt.len() - 1;
        let common = |c: &[u32]| c.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let own = self
            .model
            .resume_point(seq, common(&self.caches[seq]).min(limit));
        let donor = (0..self.seqs())
            .filter(|&d| d != seq)
            .filter_map(|d| {
                let c = common(&self.caches[d]).min(limit);
                self.model.share_point(d, c).map(|p| (p, d))
            })
            .max();
        let shared = match donor {
            Some((point, d)) if point > own => match self.model.share(d, seq, point) {
                Ok(()) => Some((point, d)),
                Err(GpuModelError::KvFull) => None,
                Err(e) => return Err(e),
            },
            _ => None,
        };
        let (start, from) = match shared {
            Some((point, d)) => {
                self.caches[seq] = self.caches[d][..point].to_vec();
                (point, Some(d))
            }
            None => {
                let start = self
                    .model
                    .rewind(seq, common(&self.caches[seq]).min(limit))?;
                self.caches[seq].truncate(start);
                (start, None)
            }
        };
        if let Some(open) = tok.token("<|im_start|>") {
            let mut turns: Vec<usize> = (start + 1..prompt.len())
                .rev()
                .filter(|&i| prompt[i] == open)
                .take(2)
                .collect();
            if let Some(system_end) = (1..prompt.len()).find(|&i| prompt[i] == open)
                && system_end > start
                && !turns.contains(&system_end)
            {
                turns.push(system_end);
            }
            self.model.set_marks(seq, turns);
        }
        self.todo[seq] = prompt[start..prompt.len() - 1].to_vec();
        Ok((start, from))
    }

    /// Free whole idle sequences, least recently used first, until `need`
    /// KV pages are free; `keep` marks sequences that must stay.
    pub fn evict(&mut self, need: usize, keep: &[bool]) -> bool {
        while self.model.free_pages() < need {
            let victim = (0..self.seqs())
                .filter(|&s| !keep[s] && !self.caches[s].is_empty())
                .min_by_key(|&s| self.used[s]);
            match victim {
                Some(s) => self.forget(s),
                None => return false,
            }
        }
        true
    }

    pub fn pages_needed(&self, seq: usize, add: usize) -> usize {
        self.model.pages_needed(seq, add)
    }

    pub fn pending(&self, seq: usize) -> usize {
        self.todo[seq].len()
    }

    /// Prefill up to `budget` queued prompt tokens of `seq`.
    pub fn prefill(&mut self, seq: usize, budget: usize) -> Result<(), GpuModelError> {
        let take = budget.min(self.todo[seq].len());
        let part: Vec<u32> = self.todo[seq].drain(..take).collect();
        let r = self.model.prefill(seq, &part);
        if r.is_err() {
            self.forget(seq);
        } else {
            self.caches[seq].extend_from_slice(&part);
        }
        r
    }

    /// Feed one token per `(seq, token)` row and return the model's picks.
    pub fn step(&mut self, rows: &[(usize, u32)], logits: bool) -> Result<Decoded, GpuModelError> {
        let r = self.model.decode(rows, logits);
        for &(seq, t) in rows {
            if r.is_ok() {
                self.caches[seq].push(t);
            } else {
                self.forget(seq);
            }
        }
        r
    }

    /// Decode two groups of one-row sequences overlapped across devices
    /// until `next` stops both; see `HybridGpuModel::pipeline`.
    pub fn pipeline(
        &mut self,
        groups: [Vec<(usize, u32)>; 2],
        logits: bool,
        mut next: impl FnMut(usize, Decoded) -> Vec<(usize, u32)>,
    ) -> Result<(), GpuModelError> {
        let caches = &mut self.caches;
        let seqs: Vec<usize> = groups.iter().flatten().map(|r| r.0).collect();
        let r = self.model.pipeline(groups, logits, |g, rows, out| {
            for &(seq, t) in rows {
                caches[seq].push(t);
            }
            next(g, out)
        });
        if r.is_err() {
            for seq in seqs {
                self.forget(seq);
            }
        }
        r
    }

    /// Keep `kept` of the `fed` tokens `seq` took in its last step.
    pub fn commit(&mut self, seq: usize, fed: usize, kept: usize) {
        if kept < fed {
            let c = &mut self.caches[seq];
            c.truncate(c.len() - (fed - kept));
        }
        self.model.commit(seq, kept);
    }

    /// Drafts for each `(seq, next)` when `head`, or none when not
    /// speculating; the draft head's cache keeps up either way.
    pub fn draft(
        &mut self,
        rows: &[(usize, u32)],
        head: bool,
    ) -> Result<Vec<Option<u32>>, GpuModelError> {
        if !self.speculate {
            return Ok(vec![None; rows.len()]);
        }
        let r = self.model.draft(rows, head);
        if r.is_err() {
            for &(seq, _) in rows {
                self.forget(seq);
            }
        }
        r
    }

    /// Drop what `seq` holds so it starts fresh next time.
    pub fn forget(&mut self, seq: usize) {
        self.caches[seq].clear();
        self.todo[seq].clear();
        let _ = self.model.rewind(seq, 0);
    }

    /// Run `prompt` alone on the best sequence and stream decoded text to
    /// `emit`, which returns false to stop.
    pub fn generate(
        &mut self,
        tok: &Tokenizer,
        prompt: &[u32],
        p: &Params,
        constraint: Option<Constraint>,
        cancel: &AtomicBool,
        emit: impl FnMut(&str) -> bool,
    ) -> Result<Outcome, GpuModelError> {
        let busy = vec![false; self.seqs()];
        let seq = self.pick(prompt, &busy).unwrap_or(0);
        self.generate_on(seq, tok, prompt, p, constraint, cancel, emit)
    }

    /// `generate` on sequence `seq`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_on(
        &mut self,
        seq: usize,
        tok: &Tokenizer,
        prompt: &[u32],
        p: &Params,
        constraint: Option<Constraint>,
        cancel: &AtomicBool,
        mut emit: impl FnMut(&str) -> bool,
    ) -> Result<Outcome, GpuModelError> {
        let (cached, _) = self.admit(tok, seq, prompt)?;
        while self.pending(seq) > 0 {
            self.prefill(seq, CHUNK)?;
        }
        let mut reply = Reply::new(tok, p.clone(), constraint);
        let mut input = prompt[prompt.len() - 1];
        let mut draft = None;
        let finish = loop {
            if cancel.load(Ordering::Relaxed) {
                break Finish::Cancelled;
            }
            let mut rows = vec![(seq, input)];
            rows.extend(draft.map(|d| (seq, d)));
            let out = self.step(&rows, reply.wants_logits())?;
            let (kept, next) = reply.verify(tok, &out, 0, draft, &mut emit);
            self.commit(seq, rows.len(), kept);
            match next {
                Ok(t) => input = t,
                Err(f) => break f,
            }
            draft = self.draft(&[(seq, input)], true)?[0];
        };
        reply.flush(finish, &mut emit);
        Ok(Outcome {
            text: reply.text,
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            completion_tokens: reply.count,
            reasoning_tokens: reply.reasoning,
            finish,
        })
    }
}

#[cfg(all(test, feature = "hip"))]
mod tests {
    use std::path::PathBuf;
    use std::{env, fs, mem};

    use zengpu_hal::{DeviceRequest, GpuInstance};
    use zengpu_hip::HipInstance;

    use super::*;

    #[test]
    fn shared_prefix_gives_same_reply_as_fresh_context() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let Ok(inst) = HipInstance::new() else { return };
        let models = [
            "lmstudio-community/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf",
            "lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
        ];
        let text =
            fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/gguf/mod.rs"))
                .unwrap();
        for name in models {
            let path = PathBuf::from(&home).join(".lmstudio/models").join(name);
            if !path.exists() {
                continue;
            }
            let g = GgufFile::open(&path).unwrap();
            let tok = Tokenizer::from_gguf(&g).unwrap();
            let devices: Vec<Arc<dyn GpuDevice>> = inst
                .enumerate_adapters()
                .into_iter()
                .take(1)
                .map(|a| Arc::from(a.open(DeviceRequest::default()).unwrap()))
                .collect();
            let prefix = &tok.encode(&text, false)[..2500];
            let ask = |tail: &str| [prefix, &tok.encode(tail, false)].concat();
            let (a, b) = (
                ask("\nSummarize the code above."),
                ask("\nList the error variants."),
            );
            let p = Params {
                max_tokens: 12,
                ..Params::default()
            };
            let cancel = AtomicBool::new(false);
            let mut warm = Session::new(Model::load(&devices, &g, 4096, 2, None).unwrap());
            let other = warm.seqs() - 1;
            warm.generate_on(0, &tok, &a, &p, None, &cancel, |_| true)
                .unwrap();
            let reused = warm
                .generate_on(other, &tok, &b, &p, None, &cancel, |_| true)
                .unwrap();
            assert!(
                reused.cached_tokens >= 2048,
                "{name}: only {} cached",
                reused.cached_tokens
            );
            drop(warm);
            let mut cold = Session::new(Model::load(&devices, &g, 4096, 1, None).unwrap());
            let fresh = cold
                .generate(&tok, &b, &p, None, &cancel, |_| true)
                .unwrap();
            assert_eq!(reused.text, fresh.text, "{name}");
        }
    }

    #[test]
    fn speculative_decode_matches_plain_greedy() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let Ok(inst) = HipInstance::new() else { return };
        let path = PathBuf::from(home).join(
            ".lmstudio/models/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf",
        );
        if !path.exists() {
            return;
        }
        let g = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let devices: Vec<Arc<dyn GpuDevice>> = inst
            .enumerate_adapters()
            .into_iter()
            .map(|a| Arc::from(a.open(DeviceRequest::default()).unwrap()))
            .collect();
        let prompt = tok.encode(
            "<|im_start|>user\nList the planets of the solar system with one fact each.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            false,
        );
        let p = Params {
            max_tokens: 96,
            ..Params::default()
        };
        let cancel = AtomicBool::new(false);
        let mut s = Session::new(Model::load(&devices, &g, 2048, 2, Some(8192)).unwrap());
        assert!(s.speculate);
        s.speculate = false;
        let plain = s
            .generate(&tok, &prompt, &p, None, &cancel, |_| true)
            .unwrap();
        s.speculate = true;
        for max_tokens in [93, 94, 95, 96, 96] {
            let q = Params {
                max_tokens,
                ..p.clone()
            };
            let spec = s
                .generate(&tok, &prompt, &q, None, &cancel, |_| true)
                .unwrap();
            assert!(spec.cached_tokens > 0);
            assert!(plain.text.starts_with(&spec.text), "{max_tokens}");
        }
    }

    #[test]
    fn batched_and_pipelined_decode_match_each_sequence_alone() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let Ok(inst) = HipInstance::new() else { return };
        let path = PathBuf::from(home)
            .join(".lmstudio/models/lmstudio-community/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf");
        if !path.exists() {
            return;
        }
        let g = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let devices: Vec<Arc<dyn GpuDevice>> = inst
            .enumerate_adapters()
            .into_iter()
            .map(|a| Arc::from(a.open(DeviceRequest::default()).unwrap()))
            .collect();
        let all = devices.clone();
        let devices = &devices[..1];
        let prompts = [
            tok.encode("The capital of France is", true),
            tok.encode("fn main() {\n    let numbers = vec![3, 1, 2];\n", true),
            tok.encode("Water boils at", true),
        ];
        let p = Params {
            max_tokens: 16,
            ..Params::default()
        };
        let cancel = AtomicBool::new(false);
        let mut alone = Session::new(Model::load(devices, &g, 1024, 1, None).unwrap());
        let want: Vec<String> = prompts
            .iter()
            .map(|q| {
                alone
                    .generate(&tok, q, &p, None, &cancel, |_| true)
                    .unwrap()
                    .text
            })
            .collect();
        drop(alone);
        let mut s = Session::new(Model::load(devices, &g, 1024, 3, None).unwrap());
        let mut replies: Vec<Reply> = (0..3).map(|_| Reply::new(&tok, p.clone(), None)).collect();
        let mut input: Vec<u32> = prompts.iter().map(|q| q[q.len() - 1]).collect();
        for (seq, q) in prompts.iter().enumerate() {
            s.admit(&tok, seq, q).unwrap();
            s.prefill(seq, CHUNK).unwrap();
        }
        let mut live = vec![0, 1, 2];
        while !live.is_empty() {
            let rows: Vec<(usize, u32)> = live.iter().map(|&q| (q, input[q])).collect();
            let out = s.step(&rows, false).unwrap();
            live.retain(|&q| {
                let i = rows.iter().position(|r| r.0 == q).unwrap();
                match replies[q].accept(&tok, out.next[i], &mut |_| true) {
                    Some(_) => false,
                    None => {
                        input[q] = out.next[i];
                        true
                    }
                }
            });
        }
        for (r, w) in replies.iter().zip(&want) {
            assert_eq!(&r.text, w);
        }
        if all.len() < 2 {
            return;
        }
        let mut s = Session::new(Model::load(&all, &g, 1024, 3, None).unwrap());
        assert!(s.model.can_pipeline());
        let mut replies: Vec<Reply> = (0..3).map(|_| Reply::new(&tok, p.clone(), None)).collect();
        for (seq, q) in prompts.iter().enumerate() {
            s.admit(&tok, seq, q).unwrap();
            s.prefill(seq, CHUNK).unwrap();
        }
        let last = |q: usize| prompts[q][prompts[q].len() - 1];
        let mut cur = [vec![0, 2], vec![1]];
        let groups = [vec![(0, last(0)), (2, last(2))], vec![(1, last(1))]];
        s.pipeline(groups, false, |g, out| {
            let mut rows = Vec::new();
            let seqs = mem::take(&mut cur[g]);
            for (i, q) in seqs.into_iter().enumerate() {
                if replies[q]
                    .accept(&tok, out.next[i], &mut |_| true)
                    .is_none()
                {
                    rows.push((q, out.next[i]));
                    cur[g].push(q);
                }
            }
            rows
        })
        .unwrap();
        for (r, w) in replies.iter().zip(&want) {
            assert_eq!(&r.text, w);
        }
    }
}
