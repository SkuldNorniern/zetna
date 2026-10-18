use std::sync::Arc;
use std::time::Instant;

use zengpu_hal::{DeviceRequest, GpuDevice, GpuInstance};
use zengpu_hip::HipInstance;
use zetna::chat::ChatTemplate;
use zetna::generate::Model;
use zetna::gguf::{GgufFile, Value};
use zetna::server::{Defaults, serve};
use zetna::tokenizer::Tokenizer;

use super::CliError;

pub fn run(
    path: &str,
    addr: &str,
    ctx: usize,
    parallel: usize,
    kv: Option<usize>,
    draft: bool,
) -> Result<(), CliError> {
    let g = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(&g).map_err(CliError::Tokenizer)?;
    let template = ChatTemplate::from_gguf(&g).map_err(CliError::Chat)?;
    let inst = HipInstance::new().map_err(CliError::Gpu)?;
    let devices: Vec<Arc<dyn GpuDevice>> = inst
        .enumerate_adapters()
        .into_iter()
        .map(|a| a.open(DeviceRequest::default()).map(Arc::from))
        .collect::<Result<_, _>>()
        .map_err(CliError::Gpu)?;
    if devices.is_empty() {
        return Err(CliError::NoDevice);
    }
    let t = Instant::now();
    let model = Model::load(&devices, &g, ctx, parallel, kv).map_err(|e| {
        eprintln!(
            "zetna: {parallel} x {ctx} token sequences did not load, lower --ctx or --parallel"
        );
        CliError::Model(e)
    })?;
    eprintln!(
        "zetna: loaded {path} on {} gpu(s) in {:.1}s, {} sequences of up to {ctx} tokens, kv pool {} tokens",
        devices.len(),
        t.elapsed().as_secs_f64(),
        model.seqs(),
        model.kv_tokens()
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
    serve(model, tok, template, names, defaults, ctx, addr, draft).map_err(CliError::Server)
}
