mod http;

use std::io::{self, BufReader};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{error, fmt};
use std::{str, thread};

use crate::chat::{ChatTemplate, RenderOptions, Reply, parse_reply};
use crate::generate::{Constraint, Finish, Model, Outcome, Params, Session};
use crate::grammar::Grammar;
use crate::json::Json;
use crate::tokenizer::Tokenizer;

use http::{EventStream, HttpError, Request, read_request, respond};

#[derive(Debug)]
pub enum ServerError {
    Bind(io::Error),
}

impl fmt::Display for ServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ServerError::Bind(e) => write!(f, "cannot listen: {e}"),
        }
    }
}

impl error::Error for ServerError {}

pub struct Defaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
}

enum Event {
    Text(String),
    Done(Result<Outcome, String>),
}

struct Job {
    prompt: String,
    params: Params,
    schema: Option<Json>,
    thinking: bool,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}

struct Shared {
    name: String,
    template: ChatTemplate,
    defaults: Defaults,
    jobs: Mutex<Sender<Job>>,
    ids: AtomicU64,
}

pub fn serve(
    model: Model,
    tok: Tokenizer,
    template: ChatTemplate,
    name: String,
    defaults: Defaults,
    ctx: usize,
    addr: &str,
) -> Result<(), ServerError> {
    let listener = TcpListener::bind(addr).map_err(ServerError::Bind)?;
    let (tx, rx) = channel();
    let tok = Arc::new(tok);
    let grammar = tok
        .eos
        .and_then(|eos| Grammar::new(Arc::clone(&tok), eos).ok());
    thread::spawn(move || worker(model, tok, grammar, ctx, rx));
    let shared = Arc::new(Shared {
        name,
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

fn worker(
    model: Model,
    tok: Arc<Tokenizer>,
    grammar: Option<Grammar>,
    ctx: usize,
    jobs: Receiver<Job>,
) {
    let mut session = Session::new(model);
    for job in jobs {
        let ids = tok.encode(&job.prompt, true);
        if ids.len() >= ctx {
            let _ = job.events.send(Event::Done(Err(format!(
                "prompt of {} tokens exceeds context of {ctx}",
                ids.len()
            ))));
            continue;
        }
        let mut params = job.params;
        params.max_tokens = params.max_tokens.min(ctx - ids.len());
        let constraint = match (&job.schema, &grammar) {
            (None, _) => None,
            (Some(schema), Some(g)) => match g.json_schema(schema) {
                Ok(matcher) => Some(Constraint {
                    matcher,
                    after_think: job.thinking,
                }),
                Err(e) => {
                    let _ = job.events.send(Event::Done(Err(e.to_string())));
                    continue;
                }
            },
            (Some(_), None) => {
                let _ = job.events.send(Event::Done(Err(
                    "json schema needs a tokenizer eos token".into(),
                )));
                continue;
            }
        };
        let events = job.events.clone();
        let cancel = Arc::clone(&job.cancel);
        let result = session.generate(&tok, &ids, &params, constraint, &job.cancel, |text| {
            let ok = events.send(Event::Text(text.to_string())).is_ok();
            if !ok {
                cancel.store(true, Ordering::Relaxed);
            }
            ok
        });
        let _ = job
            .events
            .send(Event::Done(result.map_err(|e| e.to_string())));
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
        _ => respond(
            w,
            404,
            "application/json",
            error_body("not found").as_bytes(),
            keep,
        ),
    }
}

struct ChatRequest {
    messages: Json,
    tools: Option<Json>,
    opts: RenderOptions,
    params: Params,
    schema: Option<Json>,
    stream: bool,
}

fn parse_chat(body: &[u8], d: &Defaults) -> Result<ChatRequest, String> {
    let text = str::from_utf8(body).map_err(|_| "body is not utf-8".to_string())?;
    let j = Json::parse(text).map_err(|e| format!("invalid json: {e}"))?;
    let messages = j
        .get("messages")
        .filter(|m| m.as_array().is_some())
        .cloned()
        .ok_or("messages must be an array")?;
    let tools = j
        .get("tools")
        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()))
        .cloned();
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
    match j.get("reasoning_effort").and_then(Json::as_str) {
        Some("none" | "minimal") => opts.enable_thinking = Some(false),
        Some(e) => opts.reasoning_effort = Some(e.to_string()),
        None => {}
    }
    let num = |k: &str| j.get(k).and_then(Json::as_f64);
    let stop = match j.get("stop") {
        Some(Json::String(s)) => vec![s.clone()],
        Some(Json::Array(a)) => a
            .iter()
            .filter_map(|s| s.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    };
    let params = Params {
        max_tokens: num("max_completion_tokens")
            .or(num("max_tokens"))
            .map_or(usize::MAX, |n| n.max(1.0) as usize),
        temperature: num("temperature").map_or(d.temperature, |t| t as f32),
        top_p: num("top_p").map_or(d.top_p, |t| t as f32),
        top_k: num("top_k").map_or(d.top_k, |t| t as usize),
        seed: num("seed").map_or(0x5eed, |s| s as u64),
        stop,
    };
    let schema =
        j.get("response_format")
            .and_then(|rf| match rf.get("type").and_then(Json::as_str) {
                Some("json_schema") => rf.get("json_schema").and_then(|s| s.get("schema")).cloned(),
                Some("json_object") => Some(Json::obj([("type", Json::str("object"))])),
                _ => None,
            });
    Ok(ChatRequest {
        messages,
        tools,
        opts,
        params,
        schema,
        stream: j.get("stream").and_then(Json::as_bool).unwrap_or(false),
    })
}

fn tool_calls_json(reply: &Reply, base: u64) -> Json {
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

fn finish_reason(out: &Outcome, reply: &Reply) -> &'static str {
    if !reply.tool_calls.is_empty() {
        "tool_calls"
    } else if out.finish == Finish::Length {
        "length"
    } else {
        "stop"
    }
}

fn usage(out: &Outcome) -> Json {
    Json::obj([
        ("prompt_tokens", Json::Number(out.prompt_tokens as f64)),
        (
            "prompt_tokens_details",
            Json::obj([("cached_tokens", Json::Number(out.cached_tokens as f64))]),
        ),
        (
            "completion_tokens",
            Json::Number(out.completion_tokens as f64),
        ),
        (
            "total_tokens",
            Json::Number((out.prompt_tokens + out.completion_tokens) as f64),
        ),
    ])
}

fn chat(w: &mut TcpStream, req: &Request, shared: &Shared, keep: bool) -> io::Result<()> {
    let bad = |w: &mut TcpStream, msg: String| {
        respond(
            w,
            400,
            "application/json",
            error_body(&msg).as_bytes(),
            keep,
        )
    };
    let cr = match parse_chat(&req.body, &shared.defaults) {
        Ok(cr) => cr,
        Err(msg) => return bad(w, msg),
    };
    let prompt = match shared
        .template
        .render(&cr.messages, cr.tools.as_ref(), &cr.opts)
    {
        Ok(p) => p,
        Err(e) => return bad(w, e.to_string()),
    };
    let thinking = prompt.trim_end().ends_with("<think>");
    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let job = Job {
        prompt,
        params: cr.params,
        schema: cr.schema,
        thinking,
        events: tx,
        cancel: Arc::clone(&cancel),
    };
    let sent = shared
        .jobs
        .lock()
        .map(|j| j.send(job).is_ok())
        .unwrap_or(false);
    if !sent {
        return respond(
            w,
            503,
            "application/json",
            error_body("model worker stopped").as_bytes(),
            keep,
        );
    }
    let id = shared.ids.fetch_add(1, Ordering::Relaxed);
    let base = |object: &str| {
        vec![
            ("id".to_string(), Json::str(format!("chatcmpl-{id}"))),
            ("object".to_string(), Json::str(object)),
            ("created".to_string(), Json::Number(now())),
            ("model".to_string(), Json::str(&shared.name)),
        ]
    };
    if !cr.stream {
        let mut text = String::new();
        let out = loop {
            match rx.recv() {
                Ok(Event::Text(t)) => text.push_str(&t),
                Ok(Event::Done(r)) => break r,
                Err(_) => break Err("model worker stopped".into()),
            }
        };
        let out = match out {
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
        let reply = parse_reply(&out.text, thinking);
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
        let choice = Json::obj([
            ("index", Json::Number(0.0)),
            ("message", Json::Object(msg)),
            ("finish_reason", Json::str(finish_reason(&out, &reply))),
        ]);
        let mut body = base("chat.completion");
        body.push(("choices".to_string(), Json::Array(vec![choice])));
        body.push(("usage".to_string(), usage(&out)));
        return respond(
            w,
            200,
            "application/json",
            Json::Object(body).to_string().as_bytes(),
            keep,
        );
    }

    let mut es = EventStream::start(w)?;
    let chunk = |delta: Json, finish: Option<&str>| {
        let mut c = base("chat.completion.chunk");
        let choice = Json::obj([
            ("index", Json::Number(0.0)),
            ("delta", delta),
            ("finish_reason", finish.map_or(Json::Null, Json::str)),
        ]);
        c.push(("choices".to_string(), Json::Array(vec![choice])));
        Json::Object(c).to_string()
    };
    let mut split = Splitter::new(thinking);
    let mut alive = es
        .send(&chunk(Json::obj([("role", Json::str("assistant"))]), None))
        .is_ok();
    let emit = |es: &mut EventStream<'_>, parts: Vec<(&'static str, String)>| -> bool {
        parts.into_iter().all(|(field, text)| {
            es.send(&chunk(
                Json::Object(vec![(field.to_string(), Json::str(text))]),
                None,
            ))
            .is_ok()
        })
    };
    let out = loop {
        match rx.recv() {
            Ok(Event::Text(t)) => {
                if alive && !emit(&mut es, split.push(&t)) {
                    alive = false;
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            Ok(Event::Done(r)) => break r,
            Err(_) => break Err("model worker stopped".into()),
        }
    };
    if !alive {
        return Ok(());
    }
    match out {
        Ok(out) => {
            emit(&mut es, split.finish());
            let reply = parse_reply(&out.text, thinking);
            if !reply.tool_calls.is_empty() {
                es.send(&chunk(
                    Json::obj([("tool_calls", tool_calls_json(&reply, id))]),
                    None,
                ))?;
            }
            let mut last = base("chat.completion.chunk");
            last.push((
                "choices".to_string(),
                Json::Array(vec![Json::obj([
                    ("index", Json::Number(0.0)),
                    ("delta", Json::Object(Vec::new())),
                    ("finish_reason", Json::str(finish_reason(&out, &reply))),
                ])]),
            ));
            last.push(("usage".to_string(), usage(&out)));
            es.send(&Json::Object(last).to_string())?;
        }
        Err(msg) => es.send(&error_body(&msg))?,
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
/// possible partial `</think>` or `<tool_call>` tag.
struct Splitter {
    mode: Mode,
    buf: String,
    content_started: bool,
}

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const TOOL_START: &str = "<tool_call>";

impl Splitter {
    fn new(thinking: bool) -> Self {
        Self {
            mode: if thinking {
                Mode::Reasoning
            } else {
                Mode::Content
            },
            buf: String::new(),
            content_started: false,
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
        let mut out = Vec::new();
        loop {
            match self.mode {
                Mode::Reasoning => {
                    if let Some(i) = self.buf.find(THINK_END) {
                        let r = self.take(i);
                        self.buf.drain(..THINK_END.len());
                        if !r.is_empty() {
                            out.push(("reasoning_content", r));
                        }
                        self.mode = Mode::Content;
                        continue;
                    }
                    let keep = if all { 0 } else { THINK_END.len() - 1 };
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
                            && THINK_START.starts_with(self.buf.as_str())
                            && self.buf.len() < THINK_START.len()
                        {
                            break;
                        }
                        if self.buf.starts_with(THINK_START) {
                            self.buf.drain(..THINK_START.len());
                            self.mode = Mode::Reasoning;
                            continue;
                        }
                        self.content_started = true;
                    }
                    if let Some(i) = self.buf.find(TOOL_START) {
                        let c = self.take(i);
                        if !c.trim().is_empty() {
                            out.push(("content", c.trim_end().to_string()));
                        }
                        self.mode = Mode::Tools;
                        continue;
                    }
                    let keep = if all { 0 } else { TOOL_START.len() - 1 };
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
