use std::collections::BTreeMap;

use zetna::gguf::{GgmlType, GgufFile};

use super::args::Args;
use super::{CliError, human};

pub const ABOUT: &str = "show model metadata and tensor sizes";

const USAGE: &str = "\
usage: zetna inspect <file.gguf> [flags]

  --tensors          also list every tensor";

pub fn main(rest: &[String]) -> Result<(), CliError> {
    let mut args = Args::new("inspect", rest);
    let mut tensors = false;
    while let Some(flag) = args.flag() {
        match flag {
            "--help" => return super::help(USAGE, None),
            "--tensors" => tensors = true,
            other => return Err(args.unknown(other)),
        }
    }
    let [path] = args.positional()[..] else {
        return Err(args.missing("<file.gguf>"));
    };
    run(path, tensors)
}

fn run(path: &str, list_tensors: bool) -> Result<(), CliError> {
    let g = GgufFile::open(path)?;
    let data: u64 = g.tensors.iter().map(|t| t.size).sum();
    println!(
        "{}: GGUF v{}, {}, alignment {}",
        g.path().display(),
        g.version,
        human(g.file_len()),
        g.alignment
    );
    println!(
        "architecture {}, {} tensors, {} of tensor data",
        g.architecture().unwrap_or("?"),
        g.tensors.len(),
        human(data)
    );

    println!("\nmetadata:");
    for (key, value) in &g.metadata {
        println!("  {key} = {value}");
    }

    let mut by_type: BTreeMap<GgmlType, (usize, u64)> = BTreeMap::new();
    for t in &g.tensors {
        let e = by_type.entry(t.ty).or_default();
        e.0 += 1;
        e.1 += t.size;
    }
    println!("\nby type:");
    for (ty, (count, bytes)) in &by_type {
        println!(
            "  {:<8} {count:>5} tensors  {:>10}",
            ty.name(),
            human(*bytes)
        );
    }

    let mut blocks: BTreeMap<u64, u64> = BTreeMap::new();
    let mut other = Vec::new();
    for t in &g.tensors {
        match block_index(&t.name) {
            Some(i) => *blocks.entry(i).or_default() += t.size,
            None => other.push(t),
        }
    }
    if let (Some(min), Some(max)) = (blocks.values().min(), blocks.values().max()) {
        let total: u64 = blocks.values().sum();
        println!(
            "\n{} blocks: {} total, {} to {} each",
            blocks.len(),
            human(total),
            human(*min),
            human(*max)
        );
    }
    for t in other {
        println!(
            "  {:<28} {:<8} {:>10}  {:?}",
            t.name,
            t.ty.name(),
            human(t.size),
            t.dims
        );
    }

    if list_tensors {
        println!("\ntensors:");
        for t in &g.tensors {
            println!(
                "  {:<40} {:<8} {:>10}  {:?}",
                t.name,
                t.ty.name(),
                human(t.size),
                t.dims
            );
        }
    }
    Ok(())
}

fn block_index(name: &str) -> Option<u64> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}
