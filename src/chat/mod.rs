use std::{error, fmt};

use minijinja::value::{Kwargs, Rest, ValueKind};
use minijinja::{Environment, Error as TemplateError, ErrorKind, State, Value};

use crate::gguf::{GgufFile, Value as GgufValue};
use crate::json::Json;

#[derive(Debug)]
pub enum ChatError {
    NoTemplate,
    Template(TemplateError),
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChatError::NoTemplate => write!(f, "model has no chat template"),
            ChatError::Template(e) => write!(f, "chat template: {e}"),
        }
    }
}

impl error::Error for ChatError {}

impl From<TemplateError> for ChatError {
    fn from(e: TemplateError) -> Self {
        ChatError::Template(e)
    }
}

#[derive(Debug, Clone, Default)]
pub struct RenderOptions {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
}

pub struct ChatTemplate {
    env: Environment<'static>,
    xml_calls: bool,
}

pub fn to_value(j: &Json) -> Value {
    match j {
        Json::Null => Value::from(()),
        Json::Bool(b) => Value::from(*b),
        Json::Number(n) if n.fract() == 0.0 && n.abs() < 9e15 => Value::from(*n as i64),
        Json::Number(n) => Value::from(*n),
        Json::String(s) => Value::from(s.as_str()),
        Json::Array(a) => Value::from(a.iter().map(to_value).collect::<Vec<_>>()),
        Json::Object(m) => Value::from_iter(m.iter().map(|(k, v)| (k.as_str(), to_value(v)))),
    }
}

pub fn to_json(v: &Value) -> Json {
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => Json::Null,
        ValueKind::Bool => Json::Bool(v.is_true()),
        ValueKind::Number => Json::Number(f64::try_from(v.clone()).unwrap_or(0.0)),
        ValueKind::String => Json::String(v.as_str().unwrap_or_default().to_string()),
        ValueKind::Map => Json::Object(
            v.try_iter()
                .map(|keys| {
                    keys.map(|k| {
                        let val = v.get_item(&k).unwrap_or_default();
                        (k.to_string(), to_json(&val))
                    })
                    .collect()
                })
                .unwrap_or_default(),
        ),
        _ => match v.try_iter() {
            Ok(items) => Json::Array(items.map(|i| to_json(&i)).collect()),
            Err(_) => Json::String(v.to_string()),
        },
    }
}

fn tojson(v: Value, _kwargs: Kwargs) -> String {
    to_json(&v).to_spaced()
}

fn raise_exception(msg: String) -> Result<Value, TemplateError> {
    Err(TemplateError::new(ErrorKind::InvalidOperation, msg))
}

fn string_method(
    _: &State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, TemplateError> {
    let Some(s) = value.as_str() else {
        return Err(TemplateError::from(ErrorKind::UnknownMethod));
    };
    let arg = |i: usize| args.get(i).and_then(|a| a.as_str()).unwrap_or_default();
    let chars = |i: usize| args.get(i).and_then(|a| a.as_str());
    let trim = |s: &str, left: bool, right: bool| -> String {
        let set = chars(0);
        let is = |c: char| set.map_or(c.is_whitespace(), |set| set.contains(c));
        let s = if left { s.trim_start_matches(is) } else { s };
        let s = if right { s.trim_end_matches(is) } else { s };
        s.to_string()
    };
    Ok(match method {
        "startswith" => Value::from(s.starts_with(arg(0))),
        "endswith" => Value::from(s.ends_with(arg(0))),
        "strip" => Value::from(trim(s, true, true)),
        "lstrip" => Value::from(trim(s, true, false)),
        "rstrip" => Value::from(trim(s, false, true)),
        "lower" => Value::from(s.to_lowercase()),
        "upper" => Value::from(s.to_uppercase()),
        "replace" => Value::from(s.replace(arg(0), arg(1))),
        "split" => {
            let parts: Vec<Value> = match chars(0) {
                Some(sep) => s.split(sep).map(Value::from).collect(),
                None => s.split_whitespace().map(Value::from).collect(),
            };
            Value::from(parts)
        }
        _ => return Err(TemplateError::from(ErrorKind::UnknownMethod)),
    })
}

impl ChatTemplate {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ChatError> {
        let src = g
            .get("tokenizer.chat_template")
            .and_then(GgufValue::as_str)
            .ok_or(ChatError::NoTemplate)?;
        Self::new(src.to_string())
    }

    pub fn new(src: String) -> Result<Self, ChatError> {
        let xml_calls = src.contains("<function=");
        let mut env = Environment::new();
        env.set_unknown_method_callback(string_method);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", |fmt: String, _rest: Rest<Value>| fmt);
        env.add_template_owned("chat", src)?;
        Ok(Self { env, xml_calls })
    }

    /// Text that opens a tool call in this template's format, naming the
    /// function when one is forced.
    pub fn call_prefix(&self, name: Option<&str>) -> String {
        match (self.xml_calls, name) {
            (true, Some(n)) => format!("<tool_call>\n<function={n}>\n"),
            (true, None) => "<tool_call>\n<function=".to_string(),
            (false, Some(n)) => format!("<tool_call>\n{{\"name\": \"{n}\", \"arguments\": "),
            (false, None) => "<tool_call>\n{\"name\": \"".to_string(),
        }
    }

    pub fn render(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        opts: &RenderOptions,
    ) -> Result<String, ChatError> {
        let mut ctx: Vec<(&str, Value)> = Vec::new();
        ctx.push(("messages", to_value(messages)));
        if let Some(t) = tools {
            ctx.push(("tools", to_value(t)));
        }
        ctx.push(("add_generation_prompt", Value::from(true)));
        if let Some(b) = opts.enable_thinking {
            ctx.push(("enable_thinking", Value::from(b)));
        }
        if let Some(e) = &opts.reasoning_effort {
            ctx.push(("reasoning_effort", Value::from(e.as_str())));
        }
        Ok(self
            .env
            .get_template("chat")?
            .render(Value::from_iter(ctx))?)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Json,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reply {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// Split generated text into reasoning, visible content and tool calls.
/// `thinking` is whether the prompt left a `<think>` block open.
pub fn parse_reply(text: &str, thinking: bool) -> Reply {
    let (text, thinking) = match text.trim_start().strip_prefix("<think>") {
        Some(rest) => (rest, true),
        None => (text, thinking),
    };
    let (reasoning, rest) = match text.find("</think>") {
        Some(i) => (
            Some(text[..i].trim().to_string()),
            &text[i + "</think>".len()..],
        ),
        None if thinking => (Some(text.trim().to_string()), ""),
        None => (None, text),
    };
    let mut tool_calls = Vec::new();
    let content_end = rest.find("<tool_call>").unwrap_or(rest.len());
    let mut tail = &rest[content_end..];
    while let Some(start) = tail.find("<tool_call>") {
        let body = &tail[start + "<tool_call>".len()..];
        let end = body.find("</tool_call>").unwrap_or(body.len());
        if let Some(call) = parse_call(&body[..end]) {
            tool_calls.push(call);
        }
        tail = &body[end..];
    }
    Reply {
        reasoning,
        content: rest[..content_end].trim().to_string(),
        tool_calls,
    }
}

fn parse_call(body: &str) -> Option<ToolCall> {
    let body = body.trim();
    if body.starts_with('{') {
        let j = Json::parse(body).ok()?;
        return Some(ToolCall {
            name: j.get("name")?.as_str()?.to_string(),
            arguments: j
                .get("arguments")
                .cloned()
                .unwrap_or(Json::Object(Vec::new())),
        });
    }
    let after = body.strip_prefix("<function=")?;
    let (name, mut rest) = after.split_once('>')?;
    let mut args = Vec::new();
    while let Some(i) = rest.find("<parameter=") {
        let p = &rest[i + "<parameter=".len()..];
        let (key, p) = p.split_once('>')?;
        let end = p.find("</parameter>").unwrap_or(p.len());
        let raw = p[..end].trim_matches('\n');
        let value = Json::parse(raw).unwrap_or_else(|_| Json::str(raw));
        args.push((key.to_string(), value));
        rest = &p[end..];
    }
    Some(ToolCall {
        name: name.trim().to_string(),
        arguments: Json::Object(args),
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::{env, fs};

    use super::*;

    #[test]
    fn renders_like_llama_cpp() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let path = PathBuf::from(home)
            .join(".lmstudio/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q5_K_M.gguf");
        if !path.exists() {
            return;
        }
        let t = ChatTemplate::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/chat");
        for line in fs::read_to_string(dir.join("qwen35.jsonl"))
            .unwrap()
            .lines()
        {
            let case = Json::parse(line).unwrap();
            let req = case.get("request").unwrap();
            let kwargs = req.get("chat_template_kwargs");
            let opts = RenderOptions {
                enable_thinking: kwargs
                    .and_then(|k| k.get("enable_thinking"))
                    .and_then(Json::as_bool),
                reasoning_effort: kwargs
                    .and_then(|k| k.get("reasoning_effort"))
                    .and_then(Json::as_str)
                    .map(str::to_string),
            };
            let got = t
                .render(req.get("messages").unwrap(), req.get("tools"), &opts)
                .unwrap();
            assert_eq!(got, case.get("prompt").unwrap().as_str().unwrap());
        }
    }

    #[test]
    fn parses_reasoning_and_tool_calls() {
        let r = parse_reply(
            "need weather\n</think>\n\nChecking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nSeoul\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            true,
        );
        assert_eq!(r.reasoning.as_deref(), Some("need weather"));
        assert_eq!(r.content, "Checking.");
        assert_eq!(
            r.tool_calls,
            [ToolCall {
                name: "get_weather".into(),
                arguments: Json::obj([("city", Json::str("Seoul")), ("days", Json::Number(3.0))]),
            }]
        );
    }
}
