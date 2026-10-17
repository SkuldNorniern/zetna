use std::io::{self, Write};
use std::str;
use std::sync::Arc;
use std::time::Instant;

use zengpu_hal::{AdapterRequest, DeviceRequest, GpuDevice, GpuInstance};
use zengpu_hip::HipInstance;
use zetna::gguf::GgufFile;
use zetna::gpu::{GpuModel, GpuModelError, HybridGpuModel};
use zetna::tokenizer::Tokenizer;

use super::CliError;

pub fn run(path: &str, prompt: &str, max_tokens: usize) -> Result<(), CliError> {
    let g = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(&g).map_err(CliError::Tokenizer)?;
    let inst = HipInstance::new().map_err(CliError::Gpu)?;
    let ids = tok.encode(prompt, true);
    let ctx = (ids.len() + max_tokens).next_power_of_two().max(256);
    let mut model = if g.architecture() == Some("qwen35") {
        let mut devices: Vec<Arc<dyn GpuDevice>> = Vec::new();
        for adapter in inst.enumerate_adapters() {
            devices.push(Arc::from(
                adapter
                    .open(DeviceRequest::default())
                    .map_err(CliError::Gpu)?,
            ));
        }
        if devices.is_empty() {
            return Err(CliError::NoDevice);
        }
        Model::Hybrid(HybridGpuModel::load(&devices, &g, ctx).map_err(CliError::Model)?)
    } else {
        let adapter = inst
            .request_adapter(AdapterRequest::default())
            .ok_or(CliError::NoDevice)?;
        let device: Arc<dyn GpuDevice> = Arc::from(
            adapter
                .open(DeviceRequest::default())
                .map_err(CliError::Gpu)?,
        );
        Model::Dense(Box::new(
            GpuModel::load(device, &g, ctx).map_err(CliError::Model)?,
        ))
    };

    let start = Instant::now();
    let mut next = model.forward_argmax(&ids).map_err(CliError::Model)?;
    let prefill = start.elapsed();
    let start = Instant::now();
    let mut out = io::stdout();
    let mut generated = 0;
    let mut bytes = Vec::new();
    for _ in 0..max_tokens {
        if Some(next) == tok.eos {
            break;
        }
        tok.decode_token(next, &mut bytes);
        let valid = match str::from_utf8(&bytes) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        let _ = out.write_all(&bytes[..valid]);
        let _ = out.flush();
        bytes.drain(..valid);
        generated += 1;
        next = model.forward_argmax(&[next]).map_err(CliError::Model)?;
    }
    let decode = start.elapsed();
    println!();
    eprintln!(
        "prefill {} tokens {:.1} tok/s, decode {generated} tokens {:.1} tok/s",
        ids.len(),
        ids.len() as f64 / prefill.as_secs_f64(),
        generated as f64 / decode.as_secs_f64()
    );
    Ok(())
}

enum Model {
    Dense(Box<GpuModel>),
    Hybrid(HybridGpuModel),
}

impl Model {
    fn forward_argmax(&mut self, tokens: &[u32]) -> Result<u32, GpuModelError> {
        match self {
            Model::Dense(m) => m.forward_argmax(tokens),
            Model::Hybrid(m) => m.forward_argmax(tokens),
        }
    }
}
