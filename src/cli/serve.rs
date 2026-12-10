use std::path::Path;
use std::time::Instant;

use zetna::chat::ChatTemplate;
use zetna::generate::{DRAFT_DEPTH, Model};
use zetna::gguf::{GgufFile, Value};
use zetna::gpu::KvFormat;
use zetna::server::{Defaults, serve};
use zetna::tokenizer::Tokenizer;

use super::CliError;
use super::args::Args;
use super::gpus::{self, GpuFlags};

pub const ABOUT: &str = "OpenAI-compatible server";

const USAGE: &str = "\
usage: zetna serve <file.gguf> [flags]

  --host H           listen address (default 127.0.0.1)
  --port P           listen port (default 1235)
  --ctx N            tokens per sequence (default 32768)
  --parallel N       sequences served at once (default 4)
  --kv N             kv cache tokens shared by all sequences (default all free vram)
  --draft N          tokens the mtp head drafts per pass, 0 to 3 (default 3)
  --no-draft         same as --draft 0
  --stats-log PATH   append one json line per finished request: token counts, cached
                     prefix, drafts, prefill and decode ms, generated token ids;
                     never prompt or reply text";

struct Options<'a> {
    path: &'a str,
    addr: String,
    ctx: usize,
    parallel: usize,
    kv: Option<usize>,
    draft: usize,
    stats_log: Option<&'a str>,
    gpu: GpuFlags,
}

pub fn main(rest: &[String]) -> Result<(), CliError> {
    let mut args = Args::new("serve", rest);
    let (mut host, mut port) = ("127.0.0.1", 1235u16);
    let (mut ctx, mut parallel, mut kv, mut draft) = (32768, 4, None, DRAFT_DEPTH);
    let mut stats_log = None;
    let mut gpu = GpuFlags::default();
    while let Some(flag) = args.flag() {
        match flag {
            "--help" => return super::help(USAGE, Some(gpus::USAGE)),
            "--host" => host = args.value("--host")?,
            "--port" => port = args.number("--port")?,
            "--ctx" => ctx = args.number("--ctx")?,
            "--parallel" => parallel = args.number("--parallel")?,
            "--kv" => kv = Some(args.number("--kv")?),
            "--draft" => draft = args.number::<usize>("--draft")?.min(DRAFT_DEPTH),
            "--no-draft" => draft = 0,
            "--stats-log" => stats_log = Some(args.value("--stats-log")?),
            other if gpu.take(other, &mut args)? => {}
            other => return Err(args.unknown(other)),
        }
    }
    let [path] = args.positional()[..] else {
        return Err(args.missing("<file.gguf>"));
    };
    run(Options {
        path,
        addr: format!("{host}:{port}"),
        ctx,
        parallel,
        kv,
        draft,
        stats_log,
        gpu,
    })
}

fn run(o: Options) -> Result<(), CliError> {
    let Options {
        path,
        ctx,
        parallel,
        ..
    } = o;
    let format = o.gpu.format;
    let g = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(&g).map_err(CliError::Tokenizer)?;
    let template = ChatTemplate::from_gguf(&g).map_err(CliError::Chat)?;
    let devices = o.gpu.open()?;
    let t = Instant::now();
    let model =
        Model::load_format(&devices, &g, ctx, parallel, o.kv, o.gpu.head, format).map_err(|e| {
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
        model,
        tok,
        template,
        names,
        defaults,
        ctx,
        &o.addr,
        o.draft,
        o.stats_log.map(Path::new),
    )
    .map_err(CliError::Server)
}
