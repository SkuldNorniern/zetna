use std::io;
use std::mem;
use std::net::TcpStream;

use super::http::{EventStream, Request, respond};
use super::{
    Event, Gen, Reject, Shared, Splitter, call_arguments, check_model, error_body, now, parse_body,
    render_options, response_format, sampling, start, tool_choice,
};
use crate::chat::Reply;
use crate::generate::{Finish, Outcome};
use crate::json::Json;

fn text_of(content: &Json) -> Result<String, Reject> {
    match content {
        Json::String(s) => Ok(s.clone()),
        Json::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                match part.get("type").and_then(Json::as_str) {
                    Some("input_text" | "output_text" | "text" | "summary_text") => {
                        text.push_str(part.get("text").and_then(Json::as_str).unwrap_or_default());
                    }
                    Some(other) => return Err(Reject::bad(format!("{other} input not supported"))),
                    None => return Err(Reject::bad("content part without type")),
                }
            }
            Ok(text)
        }
        Json::Null => Ok(String::new()),
        _ => Err(Reject::bad("content must be a string or an array")),
    }
}

fn message(role: &str, content: String) -> Json {
    Json::obj([("role", Json::str(role)), ("content", Json::str(content))])
}

fn to_messages(j: &Json) -> Result<Json, Reject> {
    let mut msgs = Vec::new();
    if let Some(i) = j.get("instructions").and_then(Json::as_str) {
        msgs.push(message("system", i.to_string()));
    }
    let items = match j.get("input") {
        Some(Json::String(s)) => {
            msgs.push(message("user", s.clone()));
            return Ok(Json::Array(msgs));
        }
        Some(Json::Array(items)) => items,
        _ => return Err(Reject::bad("input must be a string or an array")),
    };
    for item in items {
        let field = |k: &str| item.get(k).and_then(Json::as_str).unwrap_or_default();
        match item.get("type").and_then(Json::as_str).unwrap_or("message") {
            "message" => {
                let role = match field("role") {
                    "developer" => "system",
                    "" => "user",
                    r => r,
                };
                let content = text_of(item.get("content").unwrap_or(&Json::Null))?;
                msgs.push(message(role, content));
            }
            "function_call" => {
                let call = Json::obj([
                    ("id", Json::str(field("call_id"))),
                    ("type", Json::str("function")),
                    (
                        "function",
                        Json::obj([
                            ("name", Json::str(field("name"))),
                            (
                                "arguments",
                                call_arguments(item.get("arguments").unwrap_or(&Json::Null))?,
                            ),
                        ]),
                    ),
                ]);
                let open = match msgs.last_mut() {
                    Some(Json::Object(m))
                        if m.iter()
                            .any(|(k, v)| k == "role" && v.as_str() == Some("assistant")) =>
                    {
                        Some(m)
                    }
                    _ => None,
                };
                match open {
                    Some(m) => match m.iter_mut().find(|(k, _)| k == "tool_calls") {
                        Some((_, Json::Array(calls))) => calls.push(call),
                        _ => m.push(("tool_calls".to_string(), Json::Array(vec![call]))),
                    },
                    None => msgs.push(Json::obj([
                        ("role", Json::str("assistant")),
                        ("content", Json::str("")),
                        ("tool_calls", Json::Array(vec![call])),
                    ])),
                }
            }
            "function_call_output" => {
                let output = match item.get("output") {
                    Some(Json::String(s)) => s.clone(),
                    Some(o) => text_of(o)?,
                    None => String::new(),
                };
                msgs.push(Json::obj([
                    ("role", Json::str("tool")),
                    ("tool_call_id", Json::str(field("call_id"))),
                    ("content", Json::str(output)),
                ]));
            }
            "reasoning" => {}
            other => return Err(Reject::bad(format!("input item {other} not supported"))),
        }
    }
    Ok(Json::Array(msgs))
}

fn to_tools(tools: &[Json]) -> Option<Json> {
    let tools: Vec<Json> = tools
        .iter()
        .filter(|t| t.get("type").and_then(Json::as_str) == Some("function"))
        .map(|t| {
            if t.get("function").is_some() {
                return t.clone();
            }
            let mut f = vec![(
                "name".to_string(),
                t.get("name").cloned().unwrap_or(Json::str("")),
            )];
            for k in ["description", "parameters"] {
                if let Some(v) = t.get(k) {
                    f.push((k.to_string(), v.clone()));
                }
            }
            Json::obj([
                ("type", Json::str("function")),
                ("function", Json::Object(f)),
            ])
        })
        .collect();
    (!tools.is_empty()).then_some(Json::Array(tools))
}

fn parse(j: &Json, shared: &Shared) -> Result<Gen, Reject> {
    if j.get("previous_response_id")
        .is_some_and(|v| *v != Json::Null)
    {
        return Err(Reject::param(
            "previous_response_id",
            "previous_response_id is not supported, send the full input",
        ));
    }
    let tools = j.get("tools").and_then(Json::as_array).and_then(to_tools);
    Ok(Gen {
        messages: to_messages(j)?,
        choice: tool_choice(j, tools.as_ref())?,
        tools,
        opts: render_options(
            j,
            j.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(Json::as_str),
        ),
        params: sampling(j, &shared.defaults, &["max_output_tokens"])?,
        schema: response_format(j.get("text").and_then(|t| t.get("format")), "text.format")?,
        n: 1,
        stream: j.get("stream").and_then(Json::as_bool).unwrap_or(false),
    })
}

fn output_text(text: &str) -> Json {
    Json::obj([
        ("type", Json::str("output_text")),
        ("text", Json::str(text)),
        ("annotations", Json::Array(Vec::new())),
    ])
}

fn reasoning_item(id: u64, text: &str) -> Json {
    Json::obj([
        ("id", Json::str(format!("rs_{id}"))),
        ("type", Json::str("reasoning")),
        ("summary", Json::Array(Vec::new())),
        (
            "content",
            Json::Array(vec![Json::obj([
                ("type", Json::str("reasoning_text")),
                ("text", Json::str(text)),
            ])]),
        ),
    ])
}

fn message_item(id: u64, text: &str, status: &str) -> Json {
    let content = if status == "completed" {
        vec![output_text(text)]
    } else {
        Vec::new()
    };
    Json::obj([
        ("id", Json::str(format!("msg_{id}"))),
        ("type", Json::str("message")),
        ("status", Json::str(status)),
        ("role", Json::str("assistant")),
        ("content", Json::Array(content)),
    ])
}

fn call_items(id: u64, reply: &Reply) -> Vec<Json> {
    reply
        .tool_calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            Json::obj([
                ("id", Json::str(format!("fc_{id}_{i}"))),
                ("type", Json::str("function_call")),
                ("status", Json::str("completed")),
                ("call_id", Json::str(format!("call_{id}_{i}"))),
                ("name", Json::str(&c.name)),
                ("arguments", Json::str(c.arguments.to_string())),
            ])
        })
        .collect()
}

fn usage(out: &Outcome) -> Json {
    Json::obj([
        ("input_tokens", Json::Number(out.prompt_tokens as f64)),
        (
            "input_tokens_details",
            Json::obj([("cached_tokens", Json::Number(out.cached_tokens as f64))]),
        ),
        ("output_tokens", Json::Number(out.completion_tokens as f64)),
        (
            "output_tokens_details",
            Json::obj([(
                "reasoning_tokens",
                Json::Number(out.reasoning_tokens as f64),
            )]),
        ),
        (
            "total_tokens",
            Json::Number((out.prompt_tokens + out.completion_tokens) as f64),
        ),
    ])
}

struct Head<'a> {
    id: u64,
    created: f64,
    model: &'a str,
}

impl Head<'_> {
    fn response(&self, status: &str, output: Vec<Json>, out: Option<&Outcome>) -> Json {
        let mut r = vec![
            ("id".to_string(), Json::str(format!("resp_{}", self.id))),
            ("object".to_string(), Json::str("response")),
            ("created_at".to_string(), Json::Number(self.created)),
            ("status".to_string(), Json::str(status)),
            ("model".to_string(), Json::str(self.model)),
            ("output".to_string(), Json::Array(output)),
        ];
        let incomplete = match out {
            Some(o) if o.finish == Finish::Length => {
                Json::obj([("reason", Json::str("max_output_tokens"))])
            }
            _ => Json::Null,
        };
        r.push(("incomplete_details".to_string(), incomplete));
        r.push(("usage".to_string(), out.map_or(Json::Null, usage)));
        Json::Object(r)
    }
}

fn status(out: &Outcome) -> &'static str {
    if out.finish == Finish::Length {
        "incomplete"
    } else {
        "completed"
    }
}

pub(super) fn handle(
    w: &mut TcpStream,
    req: &Request,
    shared: &Shared,
    keep: bool,
) -> io::Result<()> {
    let run = parse_body(&req.body).and_then(|j| {
        check_model(&j, shared)?;
        let g = parse(&j, shared)?;
        Ok((g.stream, start(shared, &g, "responses")?))
    });
    let (stream, run) = match run {
        Ok(r) => r,
        Err(r) => return r.send(w, keep),
    };
    let head = Head {
        id: run.id,
        created: now(),
        model: &shared.name,
    };
    let id = run.id;
    if !stream {
        let out = match run.wait().map(|o| o.into_iter().next()) {
            Ok(Some(o)) => o,
            Ok(None) => return Ok(()),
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
        let reply = run.format.parse_reply(&out.text, run.thinking);
        let mut items = Vec::new();
        if let Some(r) = reply.reasoning.as_deref().filter(|r| !r.is_empty()) {
            items.push(reasoning_item(id, r));
        }
        if !reply.content.is_empty() || reply.tool_calls.is_empty() {
            items.push(message_item(id, &reply.content, "completed"));
        }
        items.extend(call_items(id, &reply));
        let body = head.response(status(&out), items, Some(&out));
        return respond(
            w,
            200,
            "application/json",
            body.to_string().as_bytes(),
            keep,
        );
    }

    let mut es = EventStream::start(w)?;
    let mut ev = Events {
        es: &mut es,
        seq: 0,
        done: Vec::new(),
        open: None,
        id,
    };
    let mut alive = ev.send(
        "response.created",
        vec![("response", head.response("in_progress", Vec::new(), None))],
    );
    alive = alive
        && ev.send(
            "response.in_progress",
            vec![("response", head.response("in_progress", Vec::new(), None))],
        );
    let mut split = Splitter::new(run.format, run.thinking);
    let out = loop {
        match run.events.recv() {
            Ok(Event::Text(_, t)) => {
                if alive && !ev.parts(split.push(&t)) {
                    alive = false;
                    run.cancel();
                }
            }
            Ok(Event::Done(_, r)) => break r,
            Err(_) => break Err("model worker stopped".into()),
        }
    };
    if !alive {
        return Ok(());
    }
    match out {
        Ok(out) => {
            ev.parts(split.finish());
            ev.close();
            let reply = run.format.parse_reply(&out.text, run.thinking);
            for item in call_items(id, &reply) {
                ev.call(item);
            }
            let st = status(&out);
            let done = mem::take(&mut ev.done);
            ev.send(
                &format!("response.{st}"),
                vec![("response", head.response(st, done, Some(&out)))],
            );
        }
        Err(msg) => {
            let mut r = head.response("failed", Vec::new(), None);
            if let Json::Object(f) = &mut r {
                f.push((
                    "error".to_string(),
                    Json::obj([
                        ("code", Json::str("server_error")),
                        ("message", Json::str(msg)),
                    ]),
                ));
            }
            ev.send("response.failed", vec![("response", r)]);
        }
    }
    es.finish()
}

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Reasoning,
    Message,
}

struct Open {
    kind: Kind,
    text: String,
}

/// Responses stream events, opening and closing output items as text moves
/// between reasoning and the reply.
struct Events<'a, 'w> {
    es: &'a mut EventStream<'w>,
    seq: u64,
    done: Vec<Json>,
    open: Option<Open>,
    id: u64,
}

impl Events<'_, '_> {
    fn send(&mut self, ty: &str, fields: Vec<(&str, Json)>) -> bool {
        let mut data = vec![
            ("type".to_string(), Json::str(ty)),
            ("sequence_number".to_string(), Json::Number(self.seq as f64)),
        ];
        data.extend(fields.into_iter().map(|(k, v)| (k.to_string(), v)));
        self.seq += 1;
        self.es
            .send_event(ty, &Json::Object(data).to_string())
            .is_ok()
    }

    fn index(&self) -> Json {
        Json::Number(self.done.len() as f64)
    }

    fn item_id(&self, kind: Kind) -> String {
        match kind {
            Kind::Reasoning => format!("rs_{}", self.id),
            Kind::Message => format!("msg_{}", self.id),
        }
    }

    fn parts(&mut self, parts: Vec<(&'static str, String)>) -> bool {
        parts.into_iter().all(|(field, text)| {
            let kind = if field == "reasoning_content" {
                Kind::Reasoning
            } else {
                Kind::Message
            };
            self.delta(kind, &text)
        })
    }

    fn delta(&mut self, kind: Kind, text: &str) -> bool {
        if self.open.as_ref().is_some_and(|o| o.kind != kind) {
            self.close();
        }
        if self.open.is_none() {
            let item = match kind {
                Kind::Reasoning => reasoning_item(self.id, ""),
                Kind::Message => message_item(self.id, "", "in_progress"),
            };
            self.send(
                "response.output_item.added",
                vec![("output_index", self.index()), ("item", item)],
            );
            if kind == Kind::Message {
                self.send(
                    "response.content_part.added",
                    vec![
                        ("item_id", Json::str(self.item_id(kind))),
                        ("output_index", self.index()),
                        ("content_index", Json::Number(0.0)),
                        ("part", output_text("")),
                    ],
                );
            }
            self.open = Some(Open {
                kind,
                text: String::new(),
            });
        }
        if let Some(o) = &mut self.open {
            o.text.push_str(text);
        }
        let ty = match kind {
            Kind::Reasoning => "response.reasoning_text.delta",
            Kind::Message => "response.output_text.delta",
        };
        self.send(
            ty,
            vec![
                ("item_id", Json::str(self.item_id(kind))),
                ("output_index", self.index()),
                ("content_index", Json::Number(0.0)),
                ("delta", Json::str(text)),
            ],
        )
    }

    fn close(&mut self) {
        let Some(o) = self.open.take() else { return };
        let item_id = Json::str(self.item_id(o.kind));
        let item = match o.kind {
            Kind::Reasoning => {
                self.send(
                    "response.reasoning_text.done",
                    vec![
                        ("item_id", item_id),
                        ("output_index", self.index()),
                        ("content_index", Json::Number(0.0)),
                        ("text", Json::str(&o.text)),
                    ],
                );
                reasoning_item(self.id, &o.text)
            }
            Kind::Message => {
                for (ty, k, v) in [
                    ("response.output_text.done", "text", Json::str(&o.text)),
                    ("response.content_part.done", "part", output_text(&o.text)),
                ] {
                    self.send(
                        ty,
                        vec![
                            ("item_id", item_id.clone()),
                            ("output_index", self.index()),
                            ("content_index", Json::Number(0.0)),
                            (k, v),
                        ],
                    );
                }
                message_item(self.id, &o.text, "completed")
            }
        };
        self.send(
            "response.output_item.done",
            vec![("output_index", self.index()), ("item", item.clone())],
        );
        self.done.push(item);
    }

    fn call(&mut self, item: Json) {
        let item_id = item.get("id").cloned().unwrap_or(Json::Null);
        let args = item.get("arguments").cloned().unwrap_or(Json::str(""));
        let mut added = item.clone();
        if let Json::Object(f) = &mut added {
            for (k, v) in f.iter_mut() {
                match k.as_str() {
                    "arguments" => *v = Json::str(""),
                    "status" => *v = Json::str("in_progress"),
                    _ => {}
                }
            }
        }
        self.send(
            "response.output_item.added",
            vec![("output_index", self.index()), ("item", added)],
        );
        for (ty, k) in [
            ("response.function_call_arguments.delta", "delta"),
            ("response.function_call_arguments.done", "arguments"),
        ] {
            self.send(
                ty,
                vec![
                    ("item_id", item_id.clone()),
                    ("output_index", self.index()),
                    (k, args.clone()),
                ],
            );
        }
        self.send(
            "response.output_item.done",
            vec![("output_index", self.index()), ("item", item.clone())],
        );
        self.done.push(item);
    }
}
