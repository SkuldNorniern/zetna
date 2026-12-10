use std::sync::Arc;

use zengpu::hal::GpuDevice;
use zetna::gpu::{Backend, OpenError, open_devices_picked};

use super::CliError;

/// Opens the GPUs at `pick` (indices from `zetna device`), in that order,
/// on `backend` or the first ready one, or every GPU of that backend when
/// `pick` is `None`.
pub fn open(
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
pub fn parse(v: &str) -> Result<Vec<usize>, CliError> {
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
pub fn parse_backend(v: &str) -> Result<Option<Backend>, CliError> {
    match v {
        "auto" => Ok(None),
        v => v.parse().map(Some).map_err(CliError::BadBackend),
    }
}
