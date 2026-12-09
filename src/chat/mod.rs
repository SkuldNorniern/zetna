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

/// How a model's chat format marks reasoning and tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallSyntax {
    /// `{"name": .., "arguments": ..}` between the call markers.
    Json,
    /// `<function=name><parameter=key>value</parameter></function>`.
    Xml,
    /// `call:name{key:value,..}` with strings quoted by `<|"|>`.
    Gemma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatFormat {
    pub think_open: &'static str,
    pub think_close: &'static str,
    pub call_open: &'static str,
    pub call_close: &'static str,
    pub calls: CallSyntax,
}

impl Default for ChatFormat {
    fn default() -> Self {
        Self::QWEN
    }
}

const QUOTE: &str = "<|\"|>";

impl ChatFormat {
    pub const QWEN: Self = Self {
        think_open: "<think>",
        think_close: "</think>",
        call_open: "<tool_call>",
        call_close: "</tool_call>",
        calls: CallSyntax::Json,
    };
    pub const GEMMA: Self = Self {
        think_open: "<|channel>thought",
        think_close: "<channel|>",
        call_open: "<|tool_call>",
        call_close: "<tool_call|>",
        calls: CallSyntax::Gemma,
    };

    /// The format a chat template writes.
    pub fn detect(src: &str) -> Self {
        if src.contains("<|channel>") {
            Self::GEMMA
        } else if src.contains("<function=") {
            Self {
                calls: CallSyntax::Xml,
                ..Self::QWEN
            }
        } else {
            Self::QWEN
        }
    }

    /// Whether a rendered prompt leaves a reasoning block open.
    pub fn opens_thinking(&self, prompt: &str) -> bool {
        prompt.trim_end().ends_with(self.think_open)
    }

    /// Text that opens a tool call, naming the function when one is forced.
    pub fn call_prefix(&self, name: Option<&str>) -> String {
        let open = self.call_open;
        match (self.calls, name) {
            (CallSyntax::Xml, Some(n)) => format!("{open}\n<function={n}>\n"),
            (CallSyntax::Xml, None) => format!("{open}\n<function="),
            (CallSyntax::Json, Some(n)) => format!("{open}\n{{\"name\": \"{n}\", \"arguments\": "),
            (CallSyntax::Json, None) => format!("{open}\n{{\"name\": \""),
            (CallSyntax::Gemma, Some(n)) => format!("{open}call:{n}{{"),
            (CallSyntax::Gemma, None) => format!("{open}call:"),
        }
    }

    /// Split generated text into reasoning, visible content and tool calls.
    /// `thinking` is whether the prompt left a reasoning block open.
    pub fn parse_reply(&self, text: &str, thinking: bool) -> Reply {
        let (text, thinking) = match text.trim_start().strip_prefix(self.think_open) {
            Some(rest) => (rest, true),
            None => (text, thinking),
        };
        let (reasoning, rest) = match text.find(self.think_close).filter(|_| thinking) {
            Some(i) => (
                Some(text[..i].trim().to_string()),
                &text[i + self.think_close.len()..],
            ),
            None if thinking => (Some(text.trim().to_string()), ""),
            None => (None, text),
        };
        let reasoning = reasoning.filter(|r| !r.is_empty() || thinking);
        let mut tool_calls = Vec::new();
        let content_end = rest.find(self.call_open).unwrap_or(rest.len());
        let mut tail = &rest[content_end..];
        while let Some(start) = tail.find(self.call_open) {
            let body = &tail[start + self.call_open.len()..];
            let end = body.find(self.call_close).unwrap_or(body.len());
            if let Some(call) = self.parse_call(&body[..end]) {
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

    fn parse_call(&self, body: &str) -> Option<ToolCall> {
        match self.calls {
            CallSyntax::Gemma => {
                let (name, args) = body.trim().strip_prefix("call:")?.split_once('{')?;
                let (arguments, _) = gemma_value(&format!("{{{args}"))?;
                Some(ToolCall {
                    name: name.trim().to_string(),
                    arguments,
                })
            }
            _ => parse_call(body),
        }
    }
}

/// One value of gemma's call syntax and the text after it.
fn gemma_value(s: &str) -> Option<(Json, &str)> {
    let s = s.trim_start();
    if let Some(rest) = s.strip_prefix(QUOTE) {
        let end = rest.find(QUOTE)?;
        return Some((Json::str(&rest[..end]), &rest[end + QUOTE.len()..]));
    }
    if let Some(mut rest) = s.strip_prefix('{') {
        let mut fields = Vec::new();
        loop {
            rest = rest.trim_start().trim_start_matches(',').trim_start();
            if let Some(after) = rest.strip_prefix('}') {
                return Some((Json::Object(fields), after));
            }
            let (key, after) = match rest.strip_prefix(QUOTE) {
                Some(q) => {
                    let end = q.find(QUOTE)?;
                    (
                        &q[..end],
                        q[end + QUOTE.len()..].trim_start().strip_prefix(':')?,
                    )
                }
                None => {
                    let (k, a) = rest.split_once(':')?;
                    (k.trim(), a)
                }
            };
            let (value, after) = gemma_value(after)?;
            fields.push((key.to_string(), value));
            rest = after;
        }
    }
    if let Some(mut rest) = s.strip_prefix('[') {
        let mut items = Vec::new();
        loop {
            rest = rest.trim_start().trim_start_matches(',').trim_start();
            if let Some(after) = rest.strip_prefix(']') {
                return Some((Json::Array(items), after));
            }
            let (value, after) = gemma_value(rest)?;
            items.push(value);
            rest = after;
        }
    }
    let end = s.find([',', '}', ']']).unwrap_or(s.len());
    let raw = s[..end].trim();
    let value = Json::parse(raw).unwrap_or_else(|_| Json::str(raw));
    Some((value, &s[end..]))
}

pub struct ChatTemplate {
    env: Environment<'static>,
    pub format: ChatFormat,
    /// The template reads `reasoning_effort`, not only `enable_thinking`.
    effort: bool,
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
    if value.kind() == ValueKind::Map {
        return map_method(value, method, args);
    }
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

/// The Python dict methods templates call.
fn map_method(value: &Value, method: &str, args: &[Value]) -> Result<Value, TemplateError> {
    let keys = || value.try_iter().into_iter().flatten();
    Ok(match method {
        "get" => {
            let key = args
                .first()
                .ok_or(TemplateError::from(ErrorKind::MissingArgument))?;
            match value.get_item(key).ok() {
                Some(v) if !v.is_undefined() => v,
                _ => args.get(1).cloned().unwrap_or(Value::from(())),
            }
        }
        "keys" => Value::from(keys().collect::<Vec<_>>()),
        "values" => Value::from(
            keys()
                .map(|k| value.get_item(&k).unwrap_or_default())
                .collect::<Vec<_>>(),
        ),
        "items" => Value::from(
            keys()
                .map(|k| {
                    let v = value.get_item(&k).unwrap_or_default();
                    Value::from(vec![k, v])
                })
                .collect::<Vec<_>>(),
        ),
        _ => return Err(TemplateError::from(ErrorKind::UnknownMethod)),
    })
}

/// Rewrites transformers' `{% generation %}` and `{% endgeneration %}`,
/// which only mark assistant text for training masks, as an always-true
/// `if`, keeping their whitespace control.
fn generation_blocks(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(at) = rest.find("{%") {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let Some(end) = rest.find("%}") else { break };
        let inner = &rest[2..end];
        let body = inner.trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        let left = if inner.starts_with('-') { "-" } else { "" };
        let right = if inner.ends_with('-') { "-" } else { "" };
        match body {
            "generation" => out.push_str(&format!("{{%{left} if true {right}%}}")),
            "endgeneration" => out.push_str(&format!("{{%{left} endif {right}%}}")),
            _ => out.push_str(&rest[..end + 2]),
        }
        rest = &rest[end + 2..];
    }
    out.push_str(rest);
    out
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
        let format = ChatFormat::detect(&src);
        let effort = src.contains("reasoning_effort") || !src.contains("enable_thinking");
        let mut env = Environment::new();
        env.set_unknown_method_callback(string_method);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", |fmt: String, _rest: Rest<Value>| fmt);
        env.add_template_owned("chat", generation_blocks(&src))?;
        Ok(Self {
            env,
            format,
            effort,
        })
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
        let thinking = match (opts.enable_thinking, &opts.reasoning_effort) {
            (None, Some(_)) if !self.effort => Some(true),
            (b, _) => b,
        };
        if let Some(b) = thinking {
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
    use crate::gguf::test_model;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::{env, fs};

    use super::*;

    #[test]
    fn generation_tags_and_dict_methods() {
        let src = "{%- for m in messages -%}{%- generation -%}[{{ m.get('role') }}:\
                   {{ m.get('name', 'none') }}{% for k, v in m.items() %} {{ k }}{% endfor %}]\
                   {%- endgeneration -%}{%- endfor -%}";
        let mut env = Environment::new();
        env.set_unknown_method_callback(string_method);
        env.add_template_owned("t", generation_blocks(src)).unwrap();
        let msgs = vec![BTreeMap::from([("role", "user"), ("content", "hi")])];
        let out = env
            .get_template("t")
            .unwrap()
            .render(minijinja::context!(messages => msgs));
        assert_eq!(out.unwrap(), "[user:none content role]");
    }

    #[test]
    fn renders_like_llama_cpp() {
        let Some(path) = test_model("lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf")
        else {
            return;
        };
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
        let r = ChatFormat::QWEN.parse_reply(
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
        let g = ChatFormat::GEMMA.parse_reply(
            "<|channel>thought\nneed weather<channel|>Checking.<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:3,opts:{units:[<|\"|>c<|\"|>]}}<tool_call|>",
            false,
        );
        assert_eq!(g.reasoning.as_deref(), Some("need weather"));
        assert_eq!(g.content, "Checking.");
        assert_eq!(
            g.tool_calls,
            [ToolCall {
                name: "get_weather".into(),
                arguments: Json::obj([
                    ("city", Json::str("Seoul")),
                    ("days", Json::Number(3.0)),
                    (
                        "opts",
                        Json::obj([("units", Json::Array(vec![Json::str("c")]))])
                    ),
                ]),
            }]
        );
    }
}
