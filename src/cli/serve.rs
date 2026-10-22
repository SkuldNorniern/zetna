use std::path::Path;
use std::time::Instant;

use zetna::chat::ChatTemplate;
use zetna::generate::Model;
use zetna::gguf::{GgufFile, Value};
use zetna::gpu::{Backend, HeadGpu, KvFormat};
use zetna::server::{Defaults, serve};
use zetna::tokenizer::Tokenizer;

use super::CliError;

#[allow(clippy::too_many_arguments)]
pub fn run(
    path: &str,
    addr: &str,
    ctx: usize,
    parallel: usize,
    kv: Option<usize>,
    draft: usize,
    head: HeadGpu,
    format: KvFormat,
    backend: Option<Backend>,
    pick: Option<&[usize]>,
    stats_log: Option<&Path>,
) -> Result<(), CliError> {
    let g = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(&g).map_err(CliError::Tokenizer)?;
    let template = ChatTemplate::from_gguf(&g).map_err(CliError::Chat)?;
    let devices = super::gpus::open(backend, pick)?;
    let t = Instant::now();
    let model = Model::load_format(&devices, &g, ctx, parallel, kv, head, format).map_err(|e| {
        eprintln!(
            "zetna: {parallel} x {ctx} token sequences did not load, lower --ctx or --parallel"
        );
        CliError::Model(e)
    })?;
    eprintln!(
        "zetna: loaded {path} on {} gpu(s) in {:.1}s, {} sequences of up to {ctx} tokens, kv pool {} tokens ({}, {} bytes per token)",
        devices.len(),
        t.elapsed().as_secs_f64(),
        model.seqs(),
        model.kv_tokens(),
        match format {
            KvFormat::F16 => "kv f16",
            KvFormat::Q8 => "kv int8",
            KvFormat::K8V4 => "kv int8 keys, int4 values",
        },
        model.kv_bytes_per_token()
    );
    let num = |k: &str| g.get(k).and_then(Value::as_f64);
    let defaults = Defaults {
        temperature: num("general.sampling.temp").unwrap_or(0.7) as f32,
        top_p: num("general.sampling.top_p").unwrap_or(0.8) as f32,
        top_k: num("general.sampling.top_k").unwrap_or(20.0) as usize,
    };
    let file = path.rsplit('/').next().unwrap_or(path);
    let stem = file.trim_end_matches(".gguf").to_string();
    let mut names: Vec<String> = g
        .get("general.name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .into_iter()
        .collect();
    for alias in [stem, file.to_string()] {
        if !names.contains(&alias) {
            names.push(alias);
        }
    }
    serve(
        model, tok, template, names, defaults, ctx, addr, draft, stats_log,
    )
    .map_err(CliError::Server)
}
