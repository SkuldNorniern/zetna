use std::io::{self, Write};
use std::str;
use std::time::Instant;

use zetna::generate::Model;
use zetna::gguf::GgufFile;
use zetna::gpu::{Backend, HeadGpu, KvFormat};
use zetna::tokenizer::Tokenizer;

use super::CliError;

pub fn run(
    path: &str,
    prompt: &str,
    max_tokens: usize,
    head: HeadGpu,
    format: KvFormat,
    backend: Option<Backend>,
    pick: Option<&[usize]>,
) -> Result<(), CliError> {
    let g = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(&g).map_err(CliError::Tokenizer)?;
    let ids = tok.encode(prompt, true);
    let ctx = (ids.len() + max_tokens).next_power_of_two().max(256);
    let devices = super::gpus::open(backend, pick)?;
    let mut model =
        Model::load_format(&devices, &g, ctx, 1, None, head, format).map_err(CliError::Model)?;

    let start = Instant::now();
    let Some((last, head)) = ids.split_last() else {
        return Ok(());
    };
    model.prefill(0, head).map_err(CliError::Model)?;
    let mut next = model
        .decode(&[(0, *last)], false)
        .map_err(CliError::Model)?
        .next[0];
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
        next = model
            .decode(&[(0, next)], false)
            .map_err(CliError::Model)?
            .next[0];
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
