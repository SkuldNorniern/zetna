//! `zetna inspect`: what a GGUF file holds and how big each part is.

use std::collections::BTreeMap;

use zetna::gguf::{GgmlType, GgufFile};

use super::{CliError, human};

pub fn run(path: &str, list_tensors: bool) -> Result<(), CliError> {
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

    // Per-block sizes decide how layers split across GPUs.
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

/// `N` in `blk.N.*`.
fn block_index(name: &str) -> Option<u64> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}
