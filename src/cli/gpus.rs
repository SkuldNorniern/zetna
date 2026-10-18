use std::sync::Arc;

use zengpu_hal::GpuDevice;
use zetna::gpu::open_devices;

use super::CliError;

pub fn open() -> Result<Vec<Arc<dyn GpuDevice>>, CliError> {
    let devices = open_devices().map_err(CliError::Gpu)?;
    if devices.is_empty() {
        return Err(CliError::NoDevice);
    }
    Ok(devices)
}
