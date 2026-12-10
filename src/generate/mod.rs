use std::mem;
use std::str;
use std::sync::atomic::{AtomicBool, Ordering};

use llguidance::Matcher;

use crate::chat::ChatFormat;
use crate::gpu::{Decoded, Engine, Fill, GpuModelError, Pick};
use crate::tokenizer::{TokenKind, Tokenizer};

pub type Model = Engine;

/// Tokens a lone sequence drafts ahead per pass.
pub const DRAFT_DEPTH: usize = 3;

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

/// End-of-turn tokens: the model's eos and the chat-format end markers
/// llama.cpp also treats as end of generation.
pub fn stop_tokens(tok: &Tokenizer) -> Vec<u32> {
    let mut ids: Vec<u32> = tok.eos.into_iter().collect();
    for text in [
        "<|im_end|>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<|eot_id|>",
        "<|eom_id|>",
        "<|end|>",
        "<end_of_turn>",
        "<eos>",
        "<turn|>",
        "<|tool_response>",
    ] {
        if let Some(id) = tok.token(text)
            && matches!(
                tok.kind(id),
                Some(TokenKind::Control | TokenKind::UserDefined)
            )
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
    format: ChatFormat,
    /// Token that opens a reasoning block the reply may start with itself.
    may_think: Option<u32>,
    forced: Vec<u32>,
    banned: Vec<u32>,
    pub text: String,
    pending: Vec<u8>,
    sent: usize,
    pub count: usize,
    pub reasoning: usize,
    /// Every token the reply sampled, its final stop token included.
    pub ids: Vec<u32>,
    /// Drafts offered for verification, checked or not.
    pub proposed: usize,
    /// Drafts verified and drafts accepted.
    pub drafts: (usize, usize),
    /// Drafts offered and accepted in the last pass.
    pub last: (usize, usize),
}

impl Reply {
    pub fn new(tok: &Tokenizer, p: Params, constraint: Option<Constraint>) -> Self {
        Self {
            active: constraint.as_ref().is_some_and(|c| !c.after_think),
            rng: Rng(p.seed | 1),
            stops: stop_tokens(tok),
            thinking: false,
            format: ChatFormat::default(),
            may_think: None,
            forced: Vec::new(),
            banned: Vec::new(),
            p,
            constraint,
            text: String::new(),
            pending: Vec::new(),
            sent: 0,
            count: 0,
            reasoning: 0,
            ids: Vec::new(),
            proposed: 0,
            drafts: (0, 0),
            last: (0, 0),
        }
    }

    /// Reasoning and tool-call markers of the chat format in use.
    pub fn format(mut self, format: ChatFormat) -> Self {
        self.format = format;
        self
    }

    /// The reply may open its own reasoning block with `token` before a
    /// grammar takes over.
    pub fn may_think(mut self, token: Option<u32>) -> Self {
        self.may_think = token;
        self.active &= token.is_none();
        self
    }

    /// The prompt left a reasoning block open.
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
        let f = self.format;
        let opened = self.thinking || self.text.trim_start().starts_with(f.think_open);
        if !opened {
            return Some(0);
        }
        self.text
            .find(f.think_close)
            .map(|i| i + f.think_close.len())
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
            || (self.constraint.is_some() && (self.active || self.opening()))
    }

    /// First token of a reply that may either open reasoning or start the
    /// constrained answer.
    fn opening(&self) -> bool {
        self.count == 0 && self.may_think.is_some() && !self.active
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
        let opening = self.opening();
        let think = self.may_think.filter(|_| opening);
        if opening {
            self.active = true;
        }
        let Some(m) = self.matcher() else {
            return Some(if greedy {
                argmax(&masked)
            } else {
                sample(&masked, &self.p, &mut self.rng)
            });
        };
        let mask = m.compute_mask().ok()?;
        for (t, l) in masked.iter_mut().enumerate() {
            if !mask.is_allowed(t as u32) && Some(t as u32) != think {
                *l = f32::NEG_INFINITY;
            }
        }
        let next = if greedy {
            argmax(&masked)
        } else {
            sample(&masked, &self.p, &mut self.rng)
        };
        if Some(next) == think {
            self.active = false;
            return Some(next);
        }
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
        self.ids.push(next);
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
        if self.constraint.is_some() && !self.active && self.text.contains(self.format.think_close)
        {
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
    /// and then `drafts`, for as long as each draft matches the pick before
    /// it; returns how many fed rows to keep, and the next token to feed or
    /// why the reply ended.
    pub fn verify(
        &mut self,
        tok: &Tokenizer,
        out: &Decoded,
        first: usize,
        drafts: &[u32],
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> (usize, Result<u32, Finish>) {
        let vocab = out.logits.as_ref().map_or(0, |v| v.len() / out.next.len());
        let row = |k: usize| {
            out.logits
                .as_ref()
                .map(|v| &v[(first + k) * vocab..(first + k + 1) * vocab])
        };
        let mut k = 0;
        self.last = (drafts.len(), 0);
        self.proposed += drafts.len();
        loop {
            let Some(t) = self.choose(out.next[first + k], row(k)) else {
                return (k + 1, Err(Finish::Stop));
            };
            if let Some(f) = self.accept(tok, t, emit) {
                return (k + 1, Err(f));
            }
            let Some(&d) = drafts.get(k) else {
                return (k + 1, Ok(t));
            };
            self.drafts.0 += 1;
            if d != t {
                return (k + 1, Ok(t));
            }
            self.drafts.1 += 1;
            self.last.1 += 1;
            k += 1;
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

    /// Feed the queued prompt tokens of `seq` and then `last`, returning the
    /// pick after `last` from the same pass.
    pub fn prompt(
        &mut self,
        seq: usize,
        last: u32,
        logits: bool,
    ) -> Result<Decoded, GpuModelError> {
        let mut part = mem::take(&mut self.todo[seq]);
        part.push(last);
        let r = self.model.prompt(seq, &part, logits);
        match r {
            Ok(_) => self.caches[seq].extend_from_slice(&part),
            Err(_) => self.forget(seq),
        }
        r
    }

    /// Feed one token per `(seq, token)` row and return the model's picks;
    /// `fill` names a sequence whose queued prompt tokens fill the pass up
    /// to its row budget.
    pub fn step(
        &mut self,
        rows: &[(usize, u32)],
        fill: Option<(usize, usize)>,
        logits: bool,
    ) -> Result<Decoded, GpuModelError> {
        let todo = fill.map(|(seq, budget)| (seq, budget, mem::take(&mut self.todo[seq])));
        let r = self.model.step(
            rows,
            todo.as_ref().map(|(seq, budget, t)| Fill {
                seq: *seq,
                tokens: t,
                budget: *budget,
            }),
            logits,
        );
        let took = r.as_ref().map_or(0, |r| r.1);
        if let Some((seq, _, t)) = todo {
            self.todo[seq] = t;
            self.fed(seq, took);
        }
        self.settle(rows.iter().map(|r| r.0).chain(fill.map(|f| f.0)), r.is_ok());
        for &(seq, t) in rows {
            if r.is_ok() {
                self.caches[seq].push(t);
            }
        }
        r.map(|r| r.0)
    }

    /// Move the first `took` queued prompt tokens of `seq` into its cache.
    fn fed(&mut self, seq: usize, took: usize) {
        let part: Vec<u32> = self.todo[seq].drain(..took).collect();
        self.caches[seq].extend_from_slice(&part);
    }

    /// Forget every sequence of a failed pass.
    fn settle(&mut self, seqs: impl Iterator<Item = usize>, ok: bool) {
        if !ok {
            for seq in seqs {
                self.forget(seq);
            }
        }
    }

    /// Decode two groups of sequences overlapped across devices until `next`
    /// stops both, filling passes from `fill`'s queued prompt and drafting
    /// when speculating; see `Engine::pipeline`.
    pub fn pipeline(
        &mut self,
        groups: [Vec<(usize, u32)>; 2],
        fill: Option<(usize, usize)>,
        logits: bool,
        mut next: impl FnMut(usize, &[(usize, u32)], Decoded) -> Vec<Pick>,
    ) -> Result<(), GpuModelError> {
        let todo = fill.map(|(seq, budget)| (seq, budget, mem::take(&mut self.todo[seq])));
        let caches = &mut self.caches;
        let seqs: Vec<usize> = groups.iter().flatten().map(|r| r.0).collect();
        let r = self.model.pipeline(
            groups,
            todo.as_ref().map(|(seq, budget, t)| Fill {
                seq: *seq,
                tokens: t,
                budget: *budget,
            }),
            logits,
            self.speculate,
            |g, rows, out| {
                let picks = next(g, rows, out);
                for p in &picks {
                    let fed: Vec<u32> = rows.iter().filter(|r| r.0 == p.seq).map(|r| r.1).collect();
                    caches[p.seq].extend_from_slice(&fed[..p.kept.min(fed.len())]);
                }
                picks
            },
        );
        if let Some((seq, _, t)) = todo {
            self.todo[seq] = t;
            self.fed(seq, *r.as_ref().unwrap_or(&0));
        }
        self.settle(seqs.into_iter().chain(fill.map(|f| f.0)), r.is_ok());
        r.map(|_| ())
    }

    /// Keep `kept` of the `fed` tokens `seq` took in its last step.
    pub fn commit(&mut self, seq: usize, fed: usize, kept: usize) {
        if kept < fed {
            let c = &mut self.caches[seq];
            c.truncate(c.len() - (fed - kept));
        }
        self.model.commit(seq, kept);
    }

    /// Up to `depth` drafts for each `(seq, next)`, or none when not
    /// speculating; the draft head's cache keeps up either way.
    pub fn draft(
        &mut self,
        rows: &[(usize, u32)],
        depth: usize,
    ) -> Result<Vec<Vec<u32>>, GpuModelError> {
        if !self.speculate {
            return Ok(vec![Vec::new(); rows.len()]);
        }
        let r = self.model.draft(rows, depth);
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
        let mut reply = Reply::new(tok, p.clone(), constraint);
        let mut first = Some(self.prompt(seq, prompt[prompt.len() - 1], reply.wants_logits())?);
        let mut input = 0;
        let mut drafts = Vec::new();
        let finish = loop {
            if cancel.load(Ordering::Relaxed) {
                break Finish::Cancelled;
            }
            let (out, fed) = match first.take() {
                Some(out) => (out, 0),
                None => {
                    let mut rows = vec![(seq, input)];
                    rows.extend(drafts.iter().map(|&d| (seq, d)));
                    (self.step(&rows, None, reply.wants_logits())?, rows.len())
                }
            };
            let (kept, next) = reply.verify(tok, &out, 0, &drafts, &mut emit);
            if fed > 0 {
                self.commit(seq, fed, kept);
            }
            match next {
                Ok(t) => input = t,
                Err(f) => break f,
            }
            drafts = match fed {
                0 => Vec::new(),
                _ => self.draft(&[(seq, input)], DRAFT_DEPTH)?.remove(0),
            };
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::{fs, mem};

    use crate::gguf::GgufFile;
    use crate::gpu::{HeadGpu, test_setup};

    use super::*;

    #[test]
    fn shared_prefix_gives_same_reply_as_fresh_context() {
        let models = [
            "lmstudio-community/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf",
            "lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
        ];
        let text =
            fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/gguf/mod.rs"))
                .unwrap();
        for name in models {
            let Some((path, devices, _gpu)) = test_setup(name) else {
                continue;
            };
            let devices = &devices[..1];
            let g = GgufFile::open(&path).unwrap();
            let tok = Tokenizer::from_gguf(&g).unwrap();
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
            let mut warm =
                Session::new(Model::load(devices, &g, 4096, 2, None, HeadGpu::Auto).unwrap());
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
            let mut cold =
                Session::new(Model::load(devices, &g, 4096, 1, None, HeadGpu::Auto).unwrap());
            let fresh = cold
                .generate(&tok, &b, &p, None, &cancel, |_| true)
                .unwrap();
            assert_eq!(reused.text, fresh.text, "{name}");
        }
    }

    #[test]
    fn speculative_decode_matches_plain_greedy() {
        let Some((path, devices, _gpu)) = test_setup(
            "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/Qwen3.8-27B-Uncensored-Q4_K_M.gguf",
        ) else {
            return;
        };
        let g = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let prompt = tok.encode(
            "<|im_start|>user\nList the planets of the solar system with one fact each.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            false,
        );
        let p = Params {
            max_tokens: 96,
            ..Params::default()
        };
        let cancel = AtomicBool::new(false);
        let mut s =
            Session::new(Model::load(&devices, &g, 2048, 2, Some(8192), HeadGpu::Auto).unwrap());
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
        if !s.model.can_pipeline() {
            return;
        }
        let mut replies: Vec<Reply> = (0..2).map(|_| Reply::new(&tok, p.clone(), None)).collect();
        for seq in 0..2 {
            s.admit(&tok, seq, &prompt).unwrap();
            s.prefill(seq, usize::MAX).unwrap();
        }
        let last = prompt[prompt.len() - 1];
        s.pipeline(
            [vec![(0, last)], vec![(1, last)]],
            None,
            false,
            |g, rows, out| {
                let drafts: Vec<u32> = rows[1..].iter().map(|r| r.1).collect();
                let (kept, next) = replies[g].verify(&tok, &out, 0, &drafts, &mut |_| true);
                vec![Pick {
                    seq: g,
                    kept,
                    next: next.ok(),
                }]
            },
        )
        .unwrap();
        for r in &replies {
            assert_eq!(r.count, plain.completion_tokens);
            assert!(plain.text.starts_with(&r.text));
        }
    }

    #[test]
    fn batched_and_pipelined_decode_match_each_sequence_alone() {
        let Some((path, devices, _gpu)) =
            test_setup("lmstudio-community/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf")
        else {
            return;
        };
        let g = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let all = devices.clone();
        let devices = &devices[..1];
        let prompts = [
            tok.encode("The capital of France is", true),
            tok.encode(
                &"fn main() {\n    let numbers = vec![3, 1, 2];\n".repeat(4),
                true,
            ),
            tok.encode("Water boils at", true),
        ];
        let p = Params {
            max_tokens: 16,
            ..Params::default()
        };
        let cancel = AtomicBool::new(false);
        let mut alone =
            Session::new(Model::load(devices, &g, 1024, 1, None, HeadGpu::Auto).unwrap());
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
        let mut s = Session::new(Model::load(devices, &g, 1024, 3, None, HeadGpu::Auto).unwrap());
        let mut replies: Vec<Reply> = (0..3).map(|_| Reply::new(&tok, p.clone(), None)).collect();
        let mut input: Vec<u32> = prompts.iter().map(|q| q[q.len() - 1]).collect();
        for (seq, q) in prompts.iter().enumerate() {
            s.admit(&tok, seq, q).unwrap();
            if seq != 1 {
                s.prefill(seq, usize::MAX).unwrap();
            }
        }
        let mut live = vec![0, 2];
        while !live.is_empty() {
            let rows: Vec<(usize, u32)> = live.iter().map(|&q| (q, input[q])).collect();
            let fill = (s.pending(1) > 0).then_some((1, 20));
            let out = s.step(&rows, fill, false).unwrap();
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
            if fill.is_some() && s.pending(1) == 0 {
                live.push(1);
            }
        }
        for (r, w) in replies.iter().zip(&want) {
            assert_eq!(&r.text, w);
        }
        if all.len() < 2 {
            return;
        }
        let mut s = Session::new(Model::load(&all, &g, 1024, 3, None, HeadGpu::Split).unwrap());
        assert!(s.model.can_pipeline());
        let mut replies: Vec<Reply> = (0..3).map(|_| Reply::new(&tok, p.clone(), None)).collect();
        for (seq, q) in prompts.iter().enumerate() {
            s.admit(&tok, seq, q).unwrap();
            if seq != 1 {
                s.prefill(seq, usize::MAX).unwrap();
            }
        }
        let mut input: Vec<u32> = prompts.iter().map(|q| q[q.len() - 1]).collect();
        let mut cur = [vec![0], vec![2]];
        for fill in [Some((1, 20)), None] {
            let groups = cur
                .clone()
                .map(|g| g.iter().map(|&q| (q, input[q])).collect::<Vec<_>>());
            s.pipeline(groups, fill, false, |g, _, out| {
                let mut picks = Vec::new();
                let seqs = mem::take(&mut cur[g]);
                for (i, q) in seqs.into_iter().enumerate() {
                    let done = replies[q]
                        .accept(&tok, out.next[i], &mut |_| true)
                        .is_some();
                    if !done {
                        input[q] = out.next[i];
                        cur[g].push(q);
                    }
                    picks.push(Pick {
                        seq: q,
                        kept: 1,
                        next: (!done).then_some(out.next[i]),
                    });
                }
                picks
            })
            .unwrap();
            assert_eq!(s.pending(1), 0);
            cur[1].push(1);
        }
        for (r, w) in replies.iter().zip(&want) {
            assert_eq!(&r.text, w);
        }
    }
}
