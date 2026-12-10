use std::sync::Arc;

use zengpu::hal::GpuDevice;
use zetna::gpu::{Backend, HeadGpu, KvFormat, OpenError, open_devices_picked};

use super::CliError;
use super::args::Args;

pub const USAGE: &str = "\
gpu:
  --device N[,M]     gpus by `zetna device` index, in stage order (default all of the backend)
  --backend B        auto, hip, cuda, vulkan (default auto: first ready on the picked gpus)
  --head-gpu H       output head on gpu 0, 1, split across both, or auto (default auto)
  --kv-format F      f16 (default), k8v8 (int8, ~1.9x tokens), k8v4 (int8 keys, int4 values, ~2.5x)";

/// Flags every command that loads a model takes.
pub struct GpuFlags {
    pub backend: Option<Backend>,
    pub pick: Option<Vec<usize>>,
    pub head: HeadGpu,
    pub format: KvFormat,
}

impl Default for GpuFlags {
    fn default() -> Self {
        Self {
            backend: None,
            pick: None,
            head: HeadGpu::Auto,
            format: KvFormat::F16,
        }
    }
}

impl GpuFlags {
    /// Reads `flag` and its value if it is one of these; false otherwise.
    pub fn take(&mut self, flag: &str, args: &mut Args) -> Result<bool, CliError> {
        match flag {
            "--device" => self.pick = Some(parse(args.value("--device")?)?),
            "--backend" => self.backend = parse_backend(args.value("--backend")?)?,
            "--head-gpu" => self.head = parse_head(args.value("--head-gpu")?)?,
            "--kv-format" => {
                let v = args.value("--kv-format")?;
                self.format = v.parse().map_err(CliError::BadKvFormat)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn open(&self) -> Result<Vec<Arc<dyn GpuDevice>>, CliError> {
        open(self.backend, self.pick.as_deref())
    }
}

fn parse_head(v: &str) -> Result<HeadGpu, CliError> {
    match v {
        "auto" => Ok(HeadGpu::Auto),
        "0" => Ok(HeadGpu::First),
        "1" => Ok(HeadGpu::Last),
        "split" => Ok(HeadGpu::Split),
        other => Err(CliError::BadHeadGpu(other.to_string())),
    }
}

/// Opens the GPUs at `pick` (indices from `zetna device`), in that order,
/// on `backend` or the first ready one, or every GPU of that backend when
/// `pick` is `None`.
fn open(
    backend: Option<Backend>,
    pick: Option<&[usize]>,
) -> Result<Vec<Arc<dyn GpuDevice>>, CliError> {
    let devices = open_devices_picked(backend, pick).map_err(|e| match e {
        OpenError::Gpu(e) => CliError::Gpu(e),
        e @ (OpenError::NotBuilt(_) | OpenError::NotPorted(_)) => CliError::Backend(e.to_string()),
        e => CliError::Device(e.to_string()),
    })?;
    if devices.is_empty() {
        return Err(CliError::NoDevice);
    }
    Ok(devices)
}

/// Parses `--device 1` or `--device 0,1` into GPU indices, each listed once.
fn parse(v: &str) -> Result<Vec<usize>, CliError> {
    let mut pick = Vec::new();
    for part in v.split(',') {
        let part = part.trim();
        let i: usize = part
            .parse()
            .map_err(|_| CliError::Device(format!("{part:?} is not a gpu index")))?;
        if pick.contains(&i) {
            return Err(CliError::Device(format!("gpu {i} is listed twice")));
        }
        pick.push(i);
    }
    Ok(pick)
}

/// Parses `--backend auto|hip|cuda|vulkan`; `auto` is `None`.
fn parse_backend(v: &str) -> Result<Option<Backend>, CliError> {
    match v {
        "auto" => Ok(None),
        v => v.parse().map(Some).map_err(CliError::BadBackend),
    }
}
