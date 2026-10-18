use std::sync::Arc;

use zengpu_hal::{DeviceRequest, GpuDevice, GpuInstance};

use super::CliError;

fn open_all(inst: &dyn GpuInstance) -> Result<Vec<Arc<dyn GpuDevice>>, CliError> {
    inst.enumerate_adapters()
        .into_iter()
        .map(|a| a.open(DeviceRequest::default()).map(Arc::from))
        .collect::<Result<_, _>>()
        .map_err(CliError::Gpu)
}

/// Every device of the first built backend that has any: HIP, then CUDA.
pub fn open() -> Result<Vec<Arc<dyn GpuDevice>>, CliError> {
    #[cfg(feature = "hip")]
    if let Ok(inst) = zengpu_hip::HipInstance::new() {
        let devices = open_all(&inst)?;
        if !devices.is_empty() {
            return Ok(devices);
        }
    }
    #[cfg(feature = "cuda")]
    {
        let devices = open_all(&zengpu_cuda::CudaInstance::new())?;
        if !devices.is_empty() {
            return Ok(devices);
        }
    }
    Err(CliError::NoDevice)
}
