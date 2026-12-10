mod http;
mod responses;
mod stats;

use std::collections::VecDeque;
use std::io::{self, BufReader};
use std::mem;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use std::{error, fmt};
use std::{str, thread};

use crate::chat::{self, ChatFormat, ChatTemplate, RenderOptions};
use crate::generate::{Constraint, Finish, Model, Outcome, Params, Reply, Session};
use crate::gpu::{Decoded, Pick};
use crate::grammar::Grammar;
use crate::json::Json;
use crate::tokenizer::Tokenizer;

use http::{EventStream, HttpError, Request, read_request, respond};
use stats::Stat;

#[derive(Debug)]
pub enum ServerError {
    Bind(io::Error),
    StatsLog(io::Error),
}

impl fmt::Display for ServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ServerError::Bind(e) => write!(f, "cannot listen: {e}"),
            ServerError::StatsLog(e) => write!(f, "cannot open --stats-log: {e}"),
        }
    }
}

impl error::Error for ServerError {}

pub struct Defaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
}

/// Text and outcome of choice `.0` of a request.
enum Event {
    Text(usize, String),
    Done(usize, Result<Outcome, String>),
}

struct Job {
    id: u64,
    index: usize,
    route: &'static str,
    forced: String,
    banned: Vec<&'static str>,
    prompt: String,
    params: Params,
    schema: Option<Json>,
    thinking: bool,
    format: ChatFormat,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}

impl Job {
    fn tag(&self) -> String {
        match self.index {
            0 => format!("#{}", self.id),
            i => format!("#{}.{i}", self.id),
        }
    }
}

struct Shared {
    name: String,
    aliases: Vec<String>,
    template: ChatTemplate,
    defaults: Defaults,
    jobs: Mutex<Sender<Job>>,
    ids: AtomicU64,
}

/// `names[0]` is the advertised model id; the rest are accepted aliases.
/// With `stats_log`, one JSON line of token counts per finished request is
/// appended there.
#[allow(clippy::too_many_arguments)]
pub fn serve(
    model: Model,
    tok: Tokenizer,
    template: ChatTemplate,
    mut names: Vec<String>,
    defaults: Defaults,
    ctx: usize,
    addr: &str,
    draft: usize,
    stats_log: Option<&Path>,
) -> Result<(), ServerError> {
    let stats = stats_log
        .map(stats::open)
        .transpose()
        .map_err(ServerError::StatsLog)?;
    let listener = TcpListener::bind(addr).map_err(ServerError::Bind)?;
    let (tx, rx) = channel();
    let tok = Arc::new(tok);
    let grammar = tok
        .eos
        .and_then(|eos| Grammar::new(Arc::clone(&tok), eos).ok());
    thread::spawn(move || worker(model, tok, grammar, ctx, draft, stats, rx));
    let name = names.remove(0);
    let shared = Arc::new(Shared {
        name,
        aliases: names,
        template,
        defaults,
        jobs: Mutex::new(tx),
        ids: AtomicU64::new(1),
    });
    eprintln!("zetna: serving {} on http://{addr}", shared.name);
    for stream in listener.incoming().flatten() {
        let shared = Arc::clone(&shared);
        thread::spawn(move || {
            let _ = connection(stream, &shared);
        });
    }
    Ok(())
}

/// Fewest decoding sequences worth splitting into two groups that overlap
/// across the two devices.
const PIPELINE_MIN: usize = 3;

/// Most decoding sequences that still draft; past this the batch is
/// compute bound and verifying drafts costs more than it saves.
const DRAFT_MAX: usize = 2;

/// Prompt tokens prefilled between decode steps while other replies stream.
/// Rows of a decode pass a prefilling prompt fills up to.
const FILL: usize = 128;
const PREFILL_IDLE: usize = 16384;

struct Live {
    seq: usize,
    job: Job,
    reply: Reply,
    input: u32,
    prompt_tokens: usize,
    cached: usize,
    shared_from: Option<usize>,
    admitted: Instant,
    decoding: Option<Instant>,
    drafts: Vec<u32>,
    stats: Option<Sender<Stat>>,
}

impl Live {
    /// Check `out` row `first` on and `drafts` against the reply, sending
    /// accepted text to the client and cancelling once it hangs up.
    fn verify(
        &mut self,
        tok: &Tokenizer,
        out: &Decoded,
        first: usize,
        drafts: &[u32],
    ) -> (usize, Result<u32, Finish>) {
        let (events, index) = (&self.job.events, self.job.index);
        let cancel = &self.job.cancel;
        let mut emit = |text: &str| {
            let ok = events.send(Event::Text(index, text.to_string())).is_ok();
            if !ok {
                cancel.store(true, Ordering::Relaxed);
            }
            ok
        };
        self.reply.verify(tok, out, first, drafts, &mut emit)
    }

    /// Prefill and decode seconds so far.
    fn times(&self) -> (f64, f64) {
        let now = Instant::now();
        let first = self.decoding.unwrap_or(now);
        (
            first.duration_since(self.admitted).as_secs_f64(),
            now.duration_since(first).as_secs_f64(),
        )
    }

    fn record(&mut self, finish: &'static str) {
        let Some(tx) = &self.stats else { return };
        let (prefill, decode) = self.times();
        let _ = tx.send(Stat {
            unix: now(),
            seq: self.seq,
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.cached,
            shared_from: self.shared_from,
            completion_tokens: self.reply.count,
            finish,
            draft_proposed: self.reply.proposed,
            draft_checked: self.reply.drafts.0,
            draft_accepted: self.reply.drafts.1,
            prefill_ms: prefill * 1000.0,
            decode_ms: decode * 1000.0,
            ids: mem::take(&mut self.reply.ids),
        });
    }

    fn log(&self, end: &str) {
        let (prefill, decode) = self.times();
        let rate = if decode > 0.0 {
            self.reply.count as f64 / decode
        } else {
            0.0
        };
        let accept = match self.reply.drafts {
            (0, _) => String::new(),
            (d, a) => format!(", drafts {}% accepted", a * 100 / d),
        };
        eprintln!(
            "zetna: {} {end}, {} tokens, prefill {} ({} cached) {prefill:.1}s, decode {rate:.1} tok/s{accept}",
            self.job.tag(),
            self.reply.count,
            self.prompt_tokens - self.cached,
            self.cached
        );
    }

    fn done(mut self, finish: Finish) {
        let end = match finish {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::Cancelled => "cancelled",
        };
        self.log(end);
        let (events, i) = (self.job.events.clone(), self.job.index);
        self.reply.flush(finish, &mut |t| {
            events.send(Event::Text(i, t.to_string())).is_ok()
        });
        self.record(end);
        let _ = self.job.events.send(Event::Done(
            i,
            Ok(Outcome {
                text: self.reply.text,
                prompt_tokens: self.prompt_tokens,
                cached_tokens: self.cached,
                completion_tokens: self.reply.count,
                reasoning_tokens: self.reply.reasoning,
                finish,
            }),
        ));
    }

    fn fail(mut self, e: &dyn fmt::Display) {
        self.log(&format!("error: {e}"));
        self.record("error");
        let _ = self
            .job
            .events
            .send(Event::Done(self.job.index, Err(e.to_string())));
    }
}

struct Waiting {
    job: Job,
    ids: Vec<u32>,
    reply: Reply,
}

fn prepare(job: Job, tok: &Tokenizer, grammar: Option<&Grammar>, ctx: usize) -> Option<Waiting> {
    let ids = tok.encode(&job.prompt, true);
    let fail = |msg: String| {
        eprintln!("zetna: {} rejected: {msg}", job.tag());
        let _ = job.events.send(Event::Done(job.index, Err(msg)));
        None
    };
    if ids.is_empty() || ids.len() >= ctx {
        return fail(format!(
            "prompt of {} tokens does not fit context of {ctx}",
            ids.len()
        ));
    }
    let mut params = job.params.clone();
    params.max_tokens = params.max_tokens.min(ctx - ids.len());
    let constraint = match (&job.schema, grammar) {
        (None, _) => None,
        (Some(schema), Some(g)) => match g.json_schema(schema) {
            Ok(matcher) => Some(Constraint {
                matcher,
                after_think: job.thinking,
            }),
            Err(e) => return fail(e.to_string()),
        },
        (Some(_), None) => return fail("json schema needs a tokenizer eos token".into()),
    };
    let forced = if job.forced.is_empty() {
        Vec::new()
    } else {
        tok.encode_fragment(&job.forced, true)
    };
    let banned = job.banned.iter().filter_map(|t| tok.token(t)).collect();
    let f = job.format;
    let may_think = (!job.thinking && !job.prompt.trim_end().ends_with(f.think_close))
        .then(|| tok.encode_fragment(f.think_open, true).first().copied())
        .flatten();
    let reply = Reply::new(tok, params, constraint)
        .format(f)
        .thinking(job.thinking)
        .may_think(may_think)
        .force(forced)
        .ban(banned);
    Some(Waiting { job, ids, reply })
}

fn worker(
    model: Model,
    tok: Arc<Tokenizer>,
    grammar: Option<Grammar>,
    ctx: usize,
    draft: usize,
    stats: Option<Sender<Stat>>,
    jobs: Receiver<Job>,
) {
    let mut session = Session::new(model);
    session.speculate &= draft > 0;
    let mut queue: VecDeque<Waiting> = VecDeque::new();
    let mut live: Vec<Live> = Vec::new();
    loop {
        if live.is_empty() && queue.is_empty() {
            if let Err(e) = session.model.rebalance() {
                eprintln!("zetna: expert rebalance failed: {e}");
            }
            let Ok(job) = jobs.recv() else { return };
            queue.extend(prepare(job, &tok, grammar.as_ref(), ctx));
        }
        while let Ok(job) = jobs.try_recv() {
            queue.extend(prepare(job, &tok, grammar.as_ref(), ctx));
        }
        while let Some(w) = queue.front() {
            let busy: Vec<bool> = (0..session.seqs())
                .map(|s| live.iter().any(|l| l.seq == s))
                .collect();
            let Some(seq) = session.pick(&w.ids, &busy) else {
                break;
            };
            let admitted = session.admit(&tok, seq, &w.ids);
            if admitted.is_ok() {
                let reserved: usize = live
                    .iter()
                    .map(|l| session.pages_needed(l.seq, session.pending(l.seq) + 1))
                    .sum();
                let need = reserved + session.pages_needed(seq, session.pending(seq) + 1);
                let mut keep = busy.clone();
                keep[seq] = true;
                if !session.evict(need, &keep) && !live.is_empty() {
                    break;
                }
            }
            let Some(w) = queue.pop_front() else { break };
            match admitted {
                Ok((cached, from)) => {
                    let shared = from.map_or(String::new(), |d| format!(" shared from seq {d}"));
                    eprintln!(
                        "zetna: {} {} on seq {seq}, prompt {} tokens, {cached} cached{shared}, {} active, {} queued",
                        w.job.tag(),
                        w.job.route,
                        w.ids.len(),
                        live.len() + 1,
                        queue.len()
                    );
                    live.push(Live {
                        seq,
                        input: w.ids[w.ids.len() - 1],
                        prompt_tokens: w.ids.len(),
                        cached,
                        shared_from: from,
                        reply: w.reply,
                        job: w.job,
                        admitted: Instant::now(),
                        decoding: None,
                        drafts: Vec::new(),
                        stats: stats.clone(),
                    });
                }
                Err(e) => {
                    eprintln!("zetna: {} admit failed: {e}", w.job.tag());
                    let _ = w
                        .job
                        .events
                        .send(Event::Done(w.job.index, Err(e.to_string())));
                }
            }
        }
        for l in mem::take(&mut live) {
            if l.job.cancel.load(Ordering::Relaxed) {
                l.done(Finish::Cancelled);
            } else {
                live.push(l);
            }
        }
        let ready = |session: &Session, l: &Live| session.pending(l.seq) == 0;
        if !live.iter().any(|l| ready(&session, l))
            && let Some(i) = live.iter().position(|l| !ready(&session, l))
        {
            let seq = live[i].seq;
            let whole = session.pending(seq) < PREFILL_IDLE;
            let take = match whole {
                true => session.pending(seq) + 1,
                false => PREFILL_IDLE,
            };
            let busy: Vec<bool> = (0..session.seqs())
                .map(|s| live.iter().any(|l| l.seq == s))
                .collect();
            session.evict(session.pages_needed(seq, take), &busy);
            if whole {
                let l = &mut live[i];
                match session.prompt(seq, l.input, l.reply.wants_logits()) {
                    Ok(out) => {
                        l.decoding = Some(Instant::now());
                        match l.verify(&tok, &out, 0, &[]).1 {
                            Ok(t) => l.input = t,
                            Err(f) => live.swap_remove(i).done(f),
                        }
                    }
                    Err(e) => live.swap_remove(i).fail(&e),
                }
            } else if let Err(e) = session.prefill(seq, PREFILL_IDLE) {
                live.swap_remove(i).fail(&e);
            }
        }
        let (mut decoding, waiting): (Vec<Live>, Vec<Live>) = mem::take(&mut live)
            .into_iter()
            .partition(|l| ready(&session, l));
        for l in &mut decoding {
            l.decoding.get_or_insert_with(Instant::now);
        }
        live = waiting;
        if decoding.is_empty() {
            continue;
        }
        let busy: Vec<bool> = (0..session.seqs())
            .map(|s| live.iter().chain(&decoding).any(|l| l.seq == s))
            .collect();
        let fill = live.first().map(|l| l.seq).filter(|&seq| {
            session.evict(session.pages_needed(seq, session.pending(seq)), &busy)
                || session.evict(session.pages_needed(seq, FILL), &busy)
        });
        if (decoding.len() >= PIPELINE_MIN || fill.is_some())
            && queue.is_empty()
            && session.model.can_pipeline()
        {
            let mut halves: [Vec<Live>; 2] = [Vec::new(), Vec::new()];
            for (i, l) in decoding.into_iter().enumerate() {
                halves[i % 2].push(l);
            }
            let groups = [0, 1].map(|g| {
                halves[g]
                    .iter()
                    .flat_map(|l| {
                        [(l.seq, l.input)]
                            .into_iter()
                            .chain(l.drafts.iter().map(|&d| (l.seq, d)))
                    })
                    .collect::<Vec<_>>()
            });
            let want = halves.iter().flatten().any(|l| l.reply.wants_logits());
            let mut arrived = Vec::new();
            let r = session.pipeline(groups, fill.map(|s| (s, FILL)), want, |g, rows, out| {
                while let Ok(job) = jobs.try_recv() {
                    arrived.push(job);
                }
                let mut picks = Vec::new();
                let mut first = 0;
                for mut l in mem::take(&mut halves[g]) {
                    let fed = rows[first..].iter().take_while(|r| r.0 == l.seq).count();
                    let drafts: Vec<u32> =
                        rows[first + 1..first + fed].iter().map(|r| r.1).collect();
                    let at = first;
                    first += fed;
                    if l.job.cancel.load(Ordering::Relaxed) {
                        l.done(Finish::Cancelled);
                        continue;
                    }
                    let (kept, next) = l.verify(&tok, &out, at, &drafts);
                    let go = next.as_ref().ok().copied().filter(|_| arrived.is_empty());
                    picks.push(Pick {
                        seq: l.seq,
                        kept,
                        next: go,
                    });
                    l.drafts.clear();
                    match next {
                        Ok(t) => {
                            l.input = t;
                            halves[g].push(l);
                        }
                        Err(f) => l.done(f),
                    }
                }
                picks
            });
            let [a, b] = halves;
            match r {
                Ok(()) => live.extend(a.into_iter().chain(b)),
                Err(e) => {
                    for l in a.into_iter().chain(b) {
                        l.fail(&e);
                    }
                }
            }
            for job in arrived {
                queue.extend(prepare(job, &tok, grammar.as_ref(), ctx));
            }
            continue;
        }
        loop {
            let need: usize = decoding
                .iter()
                .map(|l| session.pages_needed(l.seq, 1 + l.drafts.len()))
                .sum();
            if session.evict(need, &busy) {
                break;
            }
            match decoding.pop() {
                Some(l) => {
                    eprintln!("zetna: {} out of kv pages", l.job.tag());
                    l.done(Finish::Length);
                }
                None => break,
            }
        }
        if decoding.is_empty() {
            continue;
        }
        let rows: Vec<(usize, u32)> = decoding
            .iter()
            .flat_map(|l| {
                [(l.seq, l.input)]
                    .into_iter()
                    .chain(l.drafts.iter().map(|&d| (l.seq, d)))
            })
            .collect();
        let want = decoding.iter().any(|l| l.reply.wants_logits());
        let out = match session.step(&rows, fill.map(|s| (s, FILL)), want) {
            Ok(out) => out,
            Err(e) => {
                for l in decoding {
                    l.fail(&e);
                }
                continue;
            }
        };
        let mut first = 0;
        let mut going = Vec::with_capacity(decoding.len());
        for mut l in decoding {
            let fed = 1 + l.drafts.len();
            let drafts = mem::take(&mut l.drafts);
            let (kept, next) = l.verify(&tok, &out, first, &drafts);
            session.commit(l.seq, fed, kept);
            first += fed;
            match next {
                Ok(t) => {
                    l.input = t;
                    going.push(l);
                }
                Err(f) => l.done(f),
            }
        }
        let rows: Vec<(usize, u32)> = going.iter().map(|l| (l.seq, l.input)).collect();
        let depth = match going.len() {
            n if n <= DRAFT_MAX => draft,
            _ => 0,
        };
        match session.draft(&rows, depth) {
            Ok(drafts) => {
                for (l, d) in going.iter_mut().zip(drafts) {
                    l.drafts = d;
                }
                live.extend(going);
            }
            Err(e) => {
                for l in going {
                    l.fail(&e);
                }
            }
        }
    }
}

fn connection(stream: TcpStream, shared: &Shared) -> io::Result<()> {
    let mut w = stream.try_clone()?;
    let mut r = BufReader::new(stream);
    loop {
        let req = match read_request(&mut r) {
            Ok(Some(req)) => req,
            Ok(None) => return Ok(()),
            Err(HttpError::Io(e)) => return Err(e),
            Err(e) => {
                let (status, msg) = match e {
                    HttpError::TooLarge => (413, "request too large"),
                    HttpError::LengthRequired => (411, "content-length required"),
                    _ => (400, "malformed request"),
                };
                return respond(
                    &mut w,
                    status,
                    "application/json",
                    error_body(msg).as_bytes(),
                    false,
                );
            }
        };
        let keep = req.keep_alive();
        handle(&mut w, &req, shared, keep)?;
        if !keep {
            return Ok(());
        }
    }
}

fn error_body(msg: &str) -> String {
    Json::obj([(
        "error",
        Json::obj([
            ("message", Json::str(msg)),
            ("type", Json::str("invalid_request_error")),
        ]),
    )])
    .to_string()
}

/// A request that failed before generation, with its http status.
struct Reject {
    status: u16,
    msg: String,
    body: String,
}

impl Reject {
    fn bad(msg: impl AsRef<str>) -> Self {
        Self {
            status: 400,
            msg: msg.as_ref().to_string(),
            body: error_body(msg.as_ref()),
        }
    }

    fn param(param: &str, msg: impl AsRef<str>) -> Self {
        let msg = msg.as_ref();
        Self {
            status: 400,
            msg: msg.to_string(),
            body: Json::obj([(
                "error",
                Json::obj([
                    ("message", Json::str(msg)),
                    ("type", Json::str("invalid_request_error")),
                    ("param", Json::str(param)),
                    ("code", Json::str("invalid_value")),
                ]),
            )])
            .to_string(),
        }
    }

    fn send(&self, w: &mut TcpStream, keep: bool) -> io::Result<()> {
        eprintln!("zetna: rejected {}: {}", self.status, self.msg);
        respond(
            w,
            self.status,
            "application/json",
            self.body.as_bytes(),
            keep,
        )
    }
}

fn check_model(j: &Json, shared: &Shared) -> Result<(), Reject> {
    match j.get("model").and_then(Json::as_str) {
        Some(m) if m != shared.name && !shared.aliases.iter().any(|a| a == m) => Err(Reject {
            status: 404,
            msg: format!("unknown model {m}"),
            body: Json::obj([(
                "error",
                Json::obj([
                    (
                        "message",
                        Json::str(format!(
                            "model '{m}' not found, this server serves '{}'",
                            shared.name
                        )),
                    ),
                    ("type", Json::str("invalid_request_error")),
                    ("code", Json::str("model_not_found")),
                ]),
            )])
            .to_string(),
        }),
        _ => Ok(()),
    }
}

/// Tool call arguments arrive as a JSON string; templates need the object.
fn call_arguments(v: &Json) -> Result<Json, Reject> {
    match v {
        Json::String(s) if s.trim().is_empty() => Ok(Json::Object(Vec::new())),
        Json::String(s) => {
            Json::parse(s).map_err(|e| Reject::bad(format!("tool call arguments: {e}")))
        }
        other => Ok(other.clone()),
    }
}

fn normalize_messages(messages: &[Json]) -> Result<Json, Reject> {
    let fix_call = |call: &Json| -> Result<Json, Reject> {
        let Json::Object(fields) = call else {
            return Ok(call.clone());
        };
        let mut out = Vec::with_capacity(fields.len());
        for (k, v) in fields {
            let v = match (k.as_str(), v) {
                ("function", Json::Object(f)) => Json::Object(
                    f.iter()
                        .map(|(fk, fv)| {
                            let fv = if fk == "arguments" {
                                call_arguments(fv)?
                            } else {
                                fv.clone()
                            };
                            Ok((fk.clone(), fv))
                        })
                        .collect::<Result<_, Reject>>()?,
                ),
                _ => v.clone(),
            };
            out.push((k.clone(), v));
        }
        Ok(Json::Object(out))
    };
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let Json::Object(fields) = m else {
            out.push(m.clone());
            continue;
        };
        let mut msg = Vec::with_capacity(fields.len());
        for (k, v) in fields {
            let v = match (k.as_str(), v) {
                ("tool_calls", Json::Array(calls)) => {
                    Json::Array(calls.iter().map(fix_call).collect::<Result<_, _>>()?)
                }
                _ => v.clone(),
            };
            msg.push((k.clone(), v));
        }
        out.push(Json::Object(msg));
    }
    Ok(Json::Array(out))
}

fn render_options(j: &Json, effort: Option<&str>) -> RenderOptions {
    let kwargs = j.get("chat_template_kwargs");
    let mut opts = RenderOptions {
        enable_thinking: kwargs
            .and_then(|k| k.get("enable_thinking"))
            .and_then(Json::as_bool),
        reasoning_effort: kwargs
            .and_then(|k| k.get("reasoning_effort"))
            .and_then(Json::as_str)
            .map(str::to_string),
    };
    match effort {
        Some("none" | "minimal") => opts.enable_thinking = Some(false),
        Some(e) => opts.reasoning_effort = Some(e.to_string()),
        None => {}
    }
    opts
}

fn number(j: &Json, key: &str) -> Result<Option<f64>, Reject> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Number(n)) => Ok(Some(*n)),
        Some(_) => Err(Reject::param(key, format!("{key} must be a number"))),
    }
}

fn bounded(
    j: &Json,
    key: &str,
    ok: impl Fn(f64) -> bool,
    rule: &str,
) -> Result<Option<f64>, Reject> {
    match number(j, key)? {
        Some(n) if !ok(n) => Err(Reject::param(key, format!("{key} must be {rule}, got {n}"))),
        n => Ok(n),
    }
}

fn integer(j: &Json, key: &str, min: f64, max: f64) -> Result<Option<f64>, Reject> {
    bounded(
        j,
        key,
        |n| n.fract() == 0.0 && (min..=max).contains(&n),
        &format!("an integer from {min} to {max}"),
    )
}

/// Most choices one request may ask for.
const MAX_CHOICES: f64 = 8.0;

fn sampling(j: &Json, d: &Defaults, max_keys: &[&str]) -> Result<Params, Reject> {
    let stop = match j.get("stop") {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Json::Array(a))
            if a.len() <= 4 && a.iter().all(|s| s.as_str().is_some_and(|s| !s.is_empty())) =>
        {
            a.iter()
                .filter_map(|s| s.as_str().map(str::to_string))
                .collect()
        }
        Some(_) => {
            return Err(Reject::param(
                "stop",
                "stop must be a string or an array of up to 4 non-empty strings",
            ));
        }
    };
    let mut max_tokens = None;
    for k in max_keys {
        if let Some(n) = integer(j, k, 1.0, 1e9)? {
            max_tokens = max_tokens.or(Some(n as usize));
        }
    }
    Ok(Params {
        max_tokens: max_tokens.unwrap_or(usize::MAX),
        temperature: bounded(
            j,
            "temperature",
            |t| (0.0..=2.0).contains(&t),
            "from 0 to 2",
        )?
        .map_or(d.temperature, |t| t as f32),
        top_p: bounded(j, "top_p", |t| t > 0.0 && t <= 1.0, "above 0 and at most 1")?
            .map_or(d.top_p, |t| t as f32),
        top_k: integer(j, "top_k", 0.0, 1e6)?.map_or(d.top_k, |t| t as usize),
        seed: integer(j, "seed", -9e15, 9e15)?.map_or(0x5eed, |s| s as i64 as u64),
        stop,
    })
}

#[derive(Clone, PartialEq)]
enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

fn tool_names(tools: Option<&Json>) -> Vec<&str> {
    tools
        .and_then(Json::as_array)
        .unwrap_or_default()
        .iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Json::as_str)
        })
        .collect()
}

/// `tool_choice` in either the chat (`function.name`) or responses (`name`)
/// shape, checked against the request's tools.
fn tool_choice(j: &Json, tools: Option<&Json>) -> Result<ToolChoice, Reject> {
    let names = tool_names(tools);
    let choice = match j.get("tool_choice") {
        None | Some(Json::Null) => return Ok(ToolChoice::Auto),
        Some(Json::String(s)) => match s.as_str() {
            "auto" => return Ok(ToolChoice::Auto),
            "none" => return Ok(ToolChoice::None),
            "required" => ToolChoice::Required,
            other => {
                return Err(Reject::param(
                    "tool_choice",
                    format!("tool_choice must be none, auto, required or a function, got {other}"),
                ));
            }
        },
        Some(v) if v.get("type").and_then(Json::as_str) == Some("function") => {
            let name = v
                .get("function")
                .and_then(|f| f.get("name"))
                .or(v.get("name"))
                .and_then(Json::as_str)
                .ok_or_else(|| Reject::param("tool_choice", "tool_choice function needs a name"))?;
            if !names.contains(&name) {
                return Err(Reject::param(
                    "tool_choice",
                    format!("tool_choice names {name}, which is not in tools"),
                ));
            }
            ToolChoice::Named(name.to_string())
        }
        Some(_) => return Err(Reject::param("tool_choice", "tool_choice is not valid")),
    };
    if names.is_empty() {
        return Err(Reject::param("tool_choice", "tool_choice needs tools"));
    }
    Ok(choice)
}

/// Everything one request asks the model for.
struct Gen {
    messages: Json,
    tools: Option<Json>,
    opts: RenderOptions,
    params: Params,
    schema: Option<Json>,
    choice: ToolChoice,
    n: usize,
    stream: bool,
}

/// Rendered request queued as one job per choice.
struct Running {
    events: Receiver<Event>,
    cancels: Vec<Arc<AtomicBool>>,
    thinking: bool,
    format: ChatFormat,
    id: u64,
}

fn start(shared: &Shared, g: &Gen, route: &'static str) -> Result<Running, Reject> {
    let tools = match g.choice {
        ToolChoice::None => None,
        _ => g.tools.as_ref(),
    };
    let prompt = shared
        .template
        .render(&g.messages, tools, &g.opts)
        .map_err(|e| Reject::bad(e.to_string()))?;
    let format = shared.template.format;
    let thinking = format.opens_thinking(&prompt);
    let forced = match &g.choice {
        ToolChoice::Required => format.call_prefix(None),
        ToolChoice::Named(n) => format.call_prefix(Some(n)),
        _ => String::new(),
    };
    let banned = if g.choice == ToolChoice::None {
        vec![format.call_open]
    } else {
        Vec::new()
    };
    let (tx, rx) = channel();
    let id = shared.ids.fetch_add(1, Ordering::Relaxed);
    let mut cancels = Vec::with_capacity(g.n);
    for index in 0..g.n {
        let cancel = Arc::new(AtomicBool::new(false));
        cancels.push(Arc::clone(&cancel));
        let mut params = g.params.clone();
        params.seed = params.seed.wrapping_add(index as u64);
        let job = Job {
            id,
            index,
            route,
            forced: forced.clone(),
            banned: banned.clone(),
            prompt: prompt.clone(),
            params,
            schema: g.schema.clone(),
            thinking,
            format,
            events: tx.clone(),
            cancel,
        };
        let sent = shared
            .jobs
            .lock()
            .map(|j| j.send(job).is_ok())
            .unwrap_or(false);
        if !sent {
            return Err(Reject {
                status: 503,
                msg: "model worker stopped".into(),
                body: error_body("model worker stopped"),
            });
        }
    }
    Ok(Running {
        events: rx,
        cancels,
        thinking,
        format,
        id,
    })
}

impl Running {
    fn cancel(&self) {
        for c in &self.cancels {
            c.store(true, Ordering::Relaxed);
        }
    }

    /// Every choice's outcome, in order.
    fn wait(&self) -> Result<Vec<Outcome>, String> {
        let mut outs: Vec<Option<Outcome>> = (0..self.cancels.len()).map(|_| None).collect();
        while outs.iter().any(Option::is_none) {
            match self.events.recv() {
                Ok(Event::Text(..)) => {}
                Ok(Event::Done(i, Ok(o))) => outs[i] = Some(o),
                Ok(Event::Done(_, Err(e))) => {
                    self.cancel();
                    return Err(e);
                }
                Err(_) => return Err("model worker stopped".into()),
            }
        }
        Ok(outs.into_iter().flatten().collect())
    }
}

fn parse_body(body: &[u8]) -> Result<Json, Reject> {
    let text = str::from_utf8(body).map_err(|_| Reject::bad("body is not utf-8"))?;
    Json::parse(text).map_err(|e| Reject::bad(format!("invalid json: {e}")))
}

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs() as f64)
}

fn handle(w: &mut TcpStream, req: &Request, shared: &Shared, keep: bool) -> io::Result<()> {
    let path = req.path.split('?').next().unwrap_or_default();
    match (req.method.as_str(), path) {
        ("GET", "/health") => respond(w, 200, "application/json", br#"{"status":"ok"}"#, keep),
        ("GET", "/v1/models") => {
            let model = Json::obj([
                ("id", Json::str(&shared.name)),
                ("object", Json::str("model")),
                ("created", Json::Number(now())),
                ("owned_by", Json::str("zetna")),
            ]);
            let body = Json::obj([
                ("object", Json::str("list")),
                ("data", Json::Array(vec![model])),
            ]);
            respond(
                w,
                200,
                "application/json",
                body.to_string().as_bytes(),
                keep,
            )
        }
        ("POST", "/v1/chat/completions") => chat(w, req, shared, keep),
        ("POST", "/v1/responses") => responses::handle(w, req, shared, keep),
        _ => respond(
            w,
            404,
            "application/json",
            error_body("not found").as_bytes(),
            keep,
        ),
    }
}

fn response_format(rf: Option<&Json>, param: &str) -> Result<Option<Json>, Reject> {
    let Some(rf) = rf.filter(|v| **v != Json::Null) else {
        return Ok(None);
    };
    match rf.get("type").and_then(Json::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(Json::obj([("type", Json::str("object"))]))),
        Some("json_schema") => rf
            .get("json_schema")
            .and_then(|s| s.get("schema"))
            .or(rf.get("schema"))
            .filter(|s| matches!(s, Json::Object(_)))
            .cloned()
            .map(Some)
            .ok_or_else(|| Reject::param(param, "json_schema needs a schema object")),
        _ => Err(Reject::param(
            param,
            format!("{param} type must be text, json_object or json_schema"),
        )),
    }
}

fn parse_chat(j: &Json, d: &Defaults) -> Result<Gen, Reject> {
    let messages = j
        .get("messages")
        .and_then(Json::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| Reject::param("messages", "messages must be a non-empty array"))?;
    let tools = j
        .get("tools")
        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()))
        .cloned();
    Ok(Gen {
        messages: normalize_messages(messages)?,
        choice: tool_choice(j, tools.as_ref())?,
        tools,
        opts: render_options(j, j.get("reasoning_effort").and_then(Json::as_str)),
        params: sampling(j, d, &["max_completion_tokens", "max_tokens"])?,
        schema: response_format(j.get("response_format"), "response_format")?,
        n: integer(j, "n", 1.0, MAX_CHOICES)?.map_or(1, |n| n as usize),
        stream: j.get("stream").and_then(Json::as_bool).unwrap_or(false),
    })
}

fn tool_calls_json(reply: &chat::Reply, base: u64) -> Json {
    Json::Array(
        reply
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Json::obj([
                    ("index", Json::Number(i as f64)),
                    ("id", Json::str(format!("call_{base}_{i}"))),
                    ("type", Json::str("function")),
                    (
                        "function",
                        Json::obj([
                            ("name", Json::str(&c.name)),
                            ("arguments", Json::str(c.arguments.to_string())),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
}

fn finish_reason(out: &Outcome, reply: &chat::Reply) -> &'static str {
    if !reply.tool_calls.is_empty() {
        "tool_calls"
    } else if out.finish == Finish::Length {
        "length"
    } else {
        "stop"
    }
}

fn usage(outs: &[Outcome]) -> Json {
    let prompt = outs.first().map_or(0, |o| o.prompt_tokens);
    let cached = outs.first().map_or(0, |o| o.cached_tokens);
    let completion: usize = outs.iter().map(|o| o.completion_tokens).sum();
    let reasoning: usize = outs.iter().map(|o| o.reasoning_tokens).sum();
    Json::obj([
        ("prompt_tokens", Json::Number(prompt as f64)),
        (
            "prompt_tokens_details",
            Json::obj([("cached_tokens", Json::Number(cached as f64))]),
        ),
        ("completion_tokens", Json::Number(completion as f64)),
        (
            "completion_tokens_details",
            Json::obj([("reasoning_tokens", Json::Number(reasoning as f64))]),
        ),
        ("total_tokens", Json::Number((prompt + completion) as f64)),
    ])
}

fn chat(w: &mut TcpStream, req: &Request, shared: &Shared, keep: bool) -> io::Result<()> {
    let run = parse_body(&req.body).and_then(|j| {
        check_model(&j, shared)?;
        let g = parse_chat(&j, &shared.defaults)?;
        Ok((g.stream, start(shared, &g, "chat")?))
    });
    let (stream, run) = match run {
        Ok(r) => r,
        Err(r) => return r.send(w, keep),
    };
    let (id, thinking, n) = (run.id, run.thinking, run.cancels.len());
    let format = run.format;
    let base = |object: &str| {
        vec![
            ("id".to_string(), Json::str(format!("chatcmpl-{id}"))),
            ("object".to_string(), Json::str(object)),
            ("created".to_string(), Json::Number(now())),
            ("model".to_string(), Json::str(&shared.name)),
        ]
    };
    if !stream {
        let outs = match run.wait() {
            Ok(o) => o,
            Err(msg) => {
                return respond(
                    w,
                    500,
                    "application/json",
                    error_body(&msg).as_bytes(),
                    keep,
                );
            }
        };
        let choices = outs
            .iter()
            .enumerate()
            .map(|(i, out)| {
                let reply = format.parse_reply(&out.text, thinking);
                let mut msg = vec![
                    ("role".to_string(), Json::str("assistant")),
                    ("content".to_string(), Json::str(&reply.content)),
                ];
                if let Some(r) = &reply.reasoning {
                    msg.push(("reasoning_content".to_string(), Json::str(r)));
                }
                if !reply.tool_calls.is_empty() {
                    msg.push(("tool_calls".to_string(), tool_calls_json(&reply, id)));
                }
                Json::obj([
                    ("index", Json::Number(i as f64)),
                    ("message", Json::Object(msg)),
                    ("finish_reason", Json::str(finish_reason(out, &reply))),
                ])
            })
            .collect();
        let mut body = base("chat.completion");
        body.push(("choices".to_string(), Json::Array(choices)));
        body.push(("usage".to_string(), usage(&outs)));
        return respond(
            w,
            200,
            "application/json",
            Json::Object(body).to_string().as_bytes(),
            keep,
        );
    }

    let mut es = EventStream::start(w)?;
    let chunk = |i: usize, delta: Json, finish: Option<&str>| {
        let mut c = base("chat.completion.chunk");
        let choice = Json::obj([
            ("index", Json::Number(i as f64)),
            ("delta", delta),
            ("finish_reason", finish.map_or(Json::Null, Json::str)),
        ]);
        c.push(("choices".to_string(), Json::Array(vec![choice])));
        c
    };
    let mut split: Vec<Splitter> = (0..n).map(|_| Splitter::new(format, thinking)).collect();
    let mut alive = (0..n).all(|i| {
        es.send(
            &Json::Object(chunk(
                i,
                Json::obj([("role", Json::str("assistant"))]),
                None,
            ))
            .to_string(),
        )
        .is_ok()
    });
    let emit = |es: &mut EventStream<'_>, i: usize, parts: Vec<(&'static str, String)>| -> bool {
        parts.into_iter().all(|(field, text)| {
            es.send(
                &Json::Object(chunk(
                    i,
                    Json::Object(vec![(field.to_string(), Json::str(text))]),
                    None,
                ))
                .to_string(),
            )
            .is_ok()
        })
    };
    let mut outs: Vec<Option<Outcome>> = (0..n).map(|_| None).collect();
    let failed = loop {
        if !alive {
            run.cancel();
            return Ok(());
        }
        if outs.iter().all(Option::is_some) {
            break None;
        }
        match run.events.recv() {
            Ok(Event::Text(i, t)) => alive = emit(&mut es, i, split[i].push(&t)),
            Ok(Event::Done(i, Ok(out))) => {
                alive = emit(&mut es, i, split[i].finish());
                let reply = format.parse_reply(&out.text, thinking);
                if alive && !reply.tool_calls.is_empty() {
                    alive = es
                        .send(
                            &Json::Object(chunk(
                                i,
                                Json::obj([("tool_calls", tool_calls_json(&reply, id))]),
                                None,
                            ))
                            .to_string(),
                        )
                        .is_ok();
                }
                let mut last = chunk(
                    i,
                    Json::Object(Vec::new()),
                    Some(finish_reason(&out, &reply)),
                );
                outs[i] = Some(out);
                if outs.iter().all(Option::is_some) {
                    let all: Vec<Outcome> = outs.iter().flatten().cloned().collect();
                    last.push(("usage".to_string(), usage(&all)));
                }
                alive = alive && es.send(&Json::Object(last).to_string()).is_ok();
            }
            Ok(Event::Done(_, Err(e))) => break Some(e),
            Err(_) => break Some("model worker stopped".into()),
        }
    };
    if let Some(msg) = failed {
        run.cancel();
        es.send(&error_body(&msg))?;
    }
    es.send("[DONE]")?;
    es.finish()
}

#[derive(PartialEq)]
enum Mode {
    Reasoning,
    Content,
    Tools,
}

/// Splits streamed text into reasoning and content deltas, holding back a
/// possible partial reasoning-close or tool-call tag.
struct Splitter {
    mode: Mode,
    buf: String,
    content_started: bool,
    format: ChatFormat,
}

impl Splitter {
    fn new(format: ChatFormat, thinking: bool) -> Self {
        Self {
            mode: if thinking {
                Mode::Reasoning
            } else {
                Mode::Content
            },
            buf: String::new(),
            content_started: false,
            format,
        }
    }

    fn push(&mut self, text: &str) -> Vec<(&'static str, String)> {
        self.buf.push_str(text);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<(&'static str, String)> {
        self.drain(true)
    }

    fn take(&mut self, upto: usize) -> String {
        let mut cut = upto.min(self.buf.len());
        while !self.buf.is_char_boundary(cut) {
            cut -= 1;
        }
        self.buf.drain(..cut).collect()
    }

    fn drain(&mut self, all: bool) -> Vec<(&'static str, String)> {
        let f = self.format;
        let (think_start, think_end, tool_start) = (f.think_open, f.think_close, f.call_open);
        let mut out = Vec::new();
        loop {
            match self.mode {
                Mode::Reasoning => {
                    if let Some(i) = self.buf.find(think_end) {
                        let r = self.take(i);
                        self.buf.drain(..think_end.len());
                        if !r.is_empty() {
                            out.push(("reasoning_content", r));
                        }
                        self.mode = Mode::Content;
                        continue;
                    }
                    let keep = if all { 0 } else { think_end.len() - 1 };
                    let r = self.take(self.buf.len().saturating_sub(keep));
                    if !r.is_empty() {
                        out.push(("reasoning_content", r));
                    }
                }
                Mode::Content => {
                    if !self.content_started {
                        let trimmed = self.buf.trim_start().len();
                        self.buf.drain(..self.buf.len() - trimmed);
                        if self.buf.is_empty() {
                            break;
                        }
                        if !all
                            && think_start.starts_with(self.buf.as_str())
                            && self.buf.len() < think_start.len()
                        {
                            break;
                        }
                        if self.buf.starts_with(think_start) {
                            self.buf.drain(..think_start.len());
                            self.mode = Mode::Reasoning;
                            continue;
                        }
                        self.content_started = true;
                    }
                    if let Some(i) = self.buf.find(tool_start) {
                        let c = self.take(i);
                        if !c.trim().is_empty() {
                            out.push(("content", c.trim_end().to_string()));
                        }
                        self.mode = Mode::Tools;
                        continue;
                    }
                    let keep = if all { 0 } else { tool_start.len() - 1 };
                    let c = self.take(self.buf.len().saturating_sub(keep));
                    if !c.is_empty() {
                        out.push(("content", c));
                    }
                }
                Mode::Tools => self.buf.clear(),
            }
            break;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_requests_outside_openai_contract() {
        let d = Defaults {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
        };
        let req = |extra: &str| {
            Json::parse(&format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"ping"}}}}]{extra}}}"#
            ))
            .unwrap()
        };
        for bad in [
            r#","temperature":-1"#,
            r#","top_p":2"#,
            r#","n":0"#,
            r#","stop":42"#,
            r#","response_format":{"type":"xml"}"#,
            r#","max_tokens":0"#,
            r#","max_tokens":-3"#,
            r#","max_tokens":1.5"#,
            r#","max_tokens":-1,"max_completion_tokens":1"#,
            r#","tool_choice":{"type":"function","function":{"name":"pong"}}"#,
        ] {
            assert!(parse_chat(&req(bad), &d).is_err(), "{bad}");
        }
        let ok = parse_chat(
            &req(r#","n":2,"max_tokens":5,"tool_choice":{"type":"function","function":{"name":"ping"}}"#),
            &d,
        )
        .ok()
        .unwrap();
        assert_eq!((ok.n, ok.params.max_tokens), (2, 5));
        assert!(ok.choice == ToolChoice::Named("ping".into()));
    }
}
