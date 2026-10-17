use std::sync::Arc;

use zengpu_hal::{DeviceRequest, GpuDevice, GpuInstance};
use zengpu_hip::HipInstance;
use zetna::chat::ChatTemplate;
use zetna::generate::Model;
use zetna::gguf::{GgufFile, Value};
use zetna::server::{Defaults, serve};
use zetna::tokenizer::Tokenizer;

use super::CliError;

pub fn run(path: &str, addr: &str, ctx: usize) -> Result<(), CliError> {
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
    let model = Model::load(&devices, &g, ctx).map_err(CliError::Model)?;
    let num = |k: &str| g.get(k).and_then(Value::as_f64);
    let defaults = Defaults {
        temperature: num("general.sampling.temp").unwrap_or(0.7) as f32,
        top_p: num("general.sampling.top_p").unwrap_or(0.8) as f32,
        top_k: num("general.sampling.top_k").unwrap_or(20.0) as usize,
    };
    let name = g
        .get("general.name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| {
            path.rsplit('/')
                .next()
                .unwrap_or(path)
                .trim_end_matches(".gguf")
                .to_string()
        });
    serve(model, tok, template, name, defaults, ctx, addr).map_err(CliError::Server)
}
