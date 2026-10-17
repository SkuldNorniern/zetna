use std::io::{self, Write};
use std::str;
use std::sync::Arc;
use std::time::Instant;

use zengpu_hal::{AdapterRequest, DeviceRequest, GpuDevice, GpuInstance};
use zengpu_hip::HipInstance;
use zetna::gguf::GgufFile;
use zetna::gpu::GpuModel;
use zetna::tokenizer::Tokenizer;

use super::CliError;

pub fn run(path: &str, prompt: &str, max_tokens: usize) -> Result<(), CliError> {
    let g = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(&g).map_err(CliError::Tokenizer)?;
    let inst = HipInstance::new().map_err(CliError::Gpu)?;
    let adapter = inst
        .request_adapter(AdapterRequest::default())
        .ok_or(CliError::NoDevice)?;
    let device: Arc<dyn GpuDevice> = Arc::from(
        adapter
            .open(DeviceRequest::default())
            .map_err(CliError::Gpu)?,
    );
    let ids = tok.encode(prompt, true);
    let ctx = (ids.len() + max_tokens).next_power_of_two().max(256);
    let mut model = GpuModel::load(device, &g, ctx).map_err(CliError::Model)?;

    let start = Instant::now();
    let mut logits = Vec::new();
    for &t in &ids {
        logits = model.step(t).map_err(CliError::Model)?;
    }
    let prefill = start.elapsed();
    let start = Instant::now();
    let mut out = io::stdout();
    let mut generated = 0;
    let mut bytes = Vec::new();
    for _ in 0..max_tokens {
        let next = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap_or(0) as u32;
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
        logits = model.step(next).map_err(CliError::Model)?;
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
