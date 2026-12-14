use std::io::{self, Write};
use std::str;
use std::time::Instant;

use zetna::generate::Model;
use zetna::gguf::GgufFile;
use zetna::tokenizer::Tokenizer;

use super::CliError;
use super::args::Args;
use super::gpus::{self, GpuFlags};

pub const ABOUT: &str = "greedy generate from a prompt";

const USAGE: &str = "\
usage: zetna run <file.gguf> <prompt> [flags]

  --tokens N         tokens to generate (default 128)";

pub fn main(rest: &[String]) -> Result<(), CliError> {
    let mut args = Args::new("run", rest);
    let mut tokens = 128;
    let mut gpu = GpuFlags::default();
    while let Some(flag) = args.flag() {
        match flag {
            "--help" => return super::help(USAGE, Some(gpus::USAGE)),
            "--tokens" => tokens = args.number("--tokens")?,
            other if gpu.take(other, &mut args)? => {}
            other => return Err(args.unknown(other)),
        }
    }
    let [path, prompt] = args.positional()[..] else {
        return Err(args.missing("<file.gguf> <prompt>"));
    };
    run(path, prompt, tokens, &gpu)
}

fn run(path: &str, prompt: &str, max_tokens: usize, gpu: &GpuFlags) -> Result<(), CliError> {
    let g = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(&g).map_err(CliError::Tokenizer)?;
    let ids = tok.encode(prompt, true);
    if ids.is_empty() {
        return Ok(());
    }
    let ctx = (ids.len() + max_tokens).next_power_of_two().max(256);
    let devices = gpu.open()?;
    let mut model = Model::load_format(&devices, &g, ctx, 1, None, gpu.head, gpu.format)
        .map_err(CliError::Model)?;

    let start = Instant::now();
    let mut next = model.prompt(0, &ids, false).map_err(CliError::Model)?.next[0];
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
    if let Err(e) = model.rebalance() {
        eprintln!("zetna: expert rebalance failed: {e}");
    }
    println!();
    eprintln!(
        "prefill {} tokens {:.1} tok/s, decode {generated} tokens {:.1} tok/s",
        ids.len(),
        ids.len() as f64 / prefill.as_secs_f64(),
        generated as f64 / decode.as_secs_f64()
    );
    Ok(())
}
