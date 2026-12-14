mod engine;
mod kernels;
mod layers;
mod lookup;
mod ngram;
mod plan;
mod stage;
mod tally;
mod tier;
mod workers;

use std::str::FromStr;
use std::{error, fmt};

#[cfg(test)]
use std::env;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(test)]
use std::sync::{Mutex, MutexGuard};

#[cfg(any(feature = "hip", feature = "cuda", all(test, feature = "vulkan")))]
use zengpu::hal::GpuInstance;
#[cfg(any(feature = "hip", feature = "cuda"))]
use zengpu::hal::WaitPolicy;
use zengpu::hal::{DeviceRequest, GpuAdapter, GpuDevice, GpuError};

#[cfg(test)]
use crate::gguf::test_models;
use crate::gguf::{GgmlType, GgufError};
use crate::model::ModelError;
use crate::quant::QuantError;
#[cfg(feature = "cuda")]
use zengpu::cuda::CudaInstance;
#[cfg(all(test, feature = "vulkan"))]
use zengpu::hal::AdapterRequest;
#[cfg(feature = "hip")]
use zengpu::hip::HipInstance;
#[cfg(feature = "vulkan")]
use zengpu::vulkan::VulkanInstance;

pub use engine::{CHUNK, Decoded, Engine, Fill, HeadGpu, KvFormat, PAGE, Pick};
pub use plan::{MAX_BATCH, MAX_ROWS};

#[derive(Debug)]
pub enum GpuModelError {
    Model(ModelError),
    Gguf(GgufError),
    Gpu(GpuError),
    Tensor {
        name: String,
        ty: GgmlType,
    },
    ContextFull(usize),
    KvFull,
    EmptyPrompt,
    /// Host slots for spilled experts need `need` bytes with the reserve, the system has `free`.
    HostMemory {
        need: u64,
        free: u64,
    },
    Quant(QuantError),
}

impl fmt::Display for GpuModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuModelError::Model(e) => write!(f, "{e}"),
            GpuModelError::Gguf(e) => write!(f, "{e}"),
            GpuModelError::Gpu(e) => write!(f, "gpu: {e}"),
            GpuModelError::Tensor { name, ty } => {
                write!(f, "tensor {name} is {ty}, not supported on gpu yet")
            }
            GpuModelError::ContextFull(n) => write!(f, "context of {n} tokens is full"),
            GpuModelError::KvFull => write!(f, "kv cache pool is full"),
            GpuModelError::EmptyPrompt => write!(f, "prompt has no tokens"),
            GpuModelError::Quant(e) => write!(f, "host experts: {e}"),
            GpuModelError::HostMemory { need, free } => write!(
                f,
                "spilled experts need {} MiB of host memory, {} MiB free",
                need >> 20,
                free >> 20
            ),
        }
    }
}

impl error::Error for GpuModelError {}

impl From<ModelError> for GpuModelError {
    fn from(e: ModelError) -> Self {
        GpuModelError::Model(e)
    }
}

impl From<QuantError> for GpuModelError {
    fn from(e: QuantError) -> Self {
        GpuModelError::Quant(e)
    }
}

impl From<GgufError> for GpuModelError {
    fn from(e: GgufError) -> Self {
        GpuModelError::Gguf(e)
    }
}

impl From<GpuError> for GpuModelError {
    fn from(e: GpuError) -> Self {
        GpuModelError::Gpu(e)
    }
}

/// GPU backend for `--backend`; `None` means the first ready one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Hip,
    Cuda,
    Vulkan,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Hip => "hip",
            Backend::Cuda => "cuda",
            Backend::Vulkan => "vulkan",
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Backend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "hip" => Ok(Backend::Hip),
            "cuda" => Ok(Backend::Cuda),
            "vulkan" => Ok(Backend::Vulkan),
            other => Err(other.to_string()),
        }
    }
}

/// Why [`open_devices_picked`] opened nothing.
#[derive(Debug)]
pub enum OpenError {
    Gpu(GpuError),
    /// A picked index past the `count` gpus that have a ready backend.
    NoSuchDevice {
        index: usize,
        count: usize,
    },
    /// A picked gpu that `backend` does not drive.
    WrongBackend {
        index: usize,
        backend: Backend,
    },
    /// Two picked gpus with no ready backend in common.
    Mixed {
        first: usize,
        other: usize,
    },
    /// A backend left out of this build.
    NotBuilt(Backend),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpenError::Gpu(e) => write!(f, "gpu: {e}"),
            OpenError::NoSuchDevice { index, count: 0 } => {
                write!(f, "no gpu {index}, no gpu found")
            }
            OpenError::NoSuchDevice { index, count } => write!(
                f,
                "no gpu {index} with a ready backend, valid indices are 0 to {} (see zetna device)",
                count - 1
            ),
            OpenError::WrongBackend { index, backend } => {
                write!(f, "gpu {index} has no {backend} backend (see zetna device)")
            }
            OpenError::Mixed { first, other } => write!(
                f,
                "gpus {first} and {other} share no ready backend (see zetna device)"
            ),
            OpenError::NotBuilt(b) => write!(f, "{b} is not built into this binary"),
        }
    }
}

impl error::Error for OpenError {}

impl From<GpuError> for OpenError {
    fn from(e: GpuError) -> Self {
        OpenError::Gpu(e)
    }
}

/// How the host waits on gpus it opens. The token loop waits many times per
/// step, and yield wakes nearly as fast as spin without holding the core.
#[cfg(any(feature = "hip", feature = "cuda"))]
const WAIT: WaitPolicy = WaitPolicy::Yield;

/// Every device of the first built backend that has any, HIP then CUDA;
/// empty when none is usable.
pub fn open_devices() -> Result<Vec<Arc<dyn GpuDevice>>, GpuError> {
    match open_devices_picked(None, None) {
        Ok(devices) => Ok(devices),
        Err(OpenError::Gpu(e)) => Err(e),
        Err(_) => Ok(Vec::new()),
    }
}

/// A physical gpu as `zetna device` numbers it, with an adapter per backend that reaches it.
struct Slot {
    #[cfg_attr(not(feature = "vulkan"), expect(dead_code))]
    pci: Option<String>,
    adapters: Vec<(Backend, Box<dyn GpuAdapter>)>,
}

impl Slot {
    fn has(&self, b: Backend) -> bool {
        self.adapters.iter().any(|a| a.0 == b)
    }

    fn take(&mut self, b: Backend) -> Option<Box<dyn GpuAdapter>> {
        let i = self.adapters.iter().position(|a| a.0 == b)?;
        Some(self.adapters.swap_remove(i).1)
    }
}

/// Opens the gpus at `pick`, in that order, numbered as `zetna device`
/// lists them: HIP devices, then CUDA devices, then Vulkan devices no
/// other backend reaches. `backend` `None` takes the first backend of the
/// first picked gpu, or of the first gpu when `pick` is `None`, which then
/// opens every gpu with that backend. Vulkan is probed only when asked for
/// or when no HIP or CUDA gpu exists.
pub fn open_devices_picked(
    backend: Option<Backend>,
    pick: Option<&[usize]>,
) -> Result<Vec<Arc<dyn GpuDevice>>, OpenError> {
    match backend {
        Some(b @ Backend::Vulkan) if !cfg!(feature = "vulkan") => {
            return Err(OpenError::NotBuilt(b));
        }
        Some(b @ Backend::Hip) if !cfg!(feature = "hip") => return Err(OpenError::NotBuilt(b)),
        Some(b @ Backend::Cuda) if !cfg!(feature = "cuda") => return Err(OpenError::NotBuilt(b)),
        _ => {}
    }
    #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
    let mut gpus: Vec<Slot> = Vec::new();
    #[cfg(feature = "hip")]
    if let Ok(inst) = HipInstance::with_wait(WAIT) {
        let infos = inst.device_infos();
        for (i, a) in inst.enumerate_adapters().into_iter().enumerate() {
            let pci = infos.get(i).map(|d| d.pci_bus_id.clone());
            gpus.push(Slot {
                pci: pci.filter(|p| !p.is_empty()),
                adapters: vec![(Backend::Hip, a)],
            });
        }
    }
    #[cfg(feature = "cuda")]
    gpus.extend(
        CudaInstance::with_wait(WAIT)
            .enumerate_adapters()
            .into_iter()
            .map(|a| Slot {
                pci: None,
                adapters: vec![(Backend::Cuda, a)],
            }),
    );
    #[cfg(feature = "vulkan")]
    if backend == Some(Backend::Vulkan) || gpus.is_empty() {
        add_vulkan(&mut gpus);
    }

    let count = gpus.len();
    let first_backend = |i: usize| gpus[i].adapters.first().map(|a| a.0);
    let order: Vec<usize> = match pick {
        Some(p) => p.to_vec(),
        None => {
            let first = backend.or_else(|| (0..count).find_map(first_backend));
            (0..count)
                .filter(|&i| first.is_some_and(|b| gpus[i].has(b)))
                .collect()
        }
    };
    if let Some(&index) = order.iter().find(|&&i| i >= count) {
        return Err(OpenError::NoSuchDevice { index, count });
    }
    let Some(&first) = order.first() else {
        return Ok(Vec::new());
    };
    let Some(chosen) = backend.or_else(|| first_backend(first)) else {
        return Ok(Vec::new());
    };
    if let Some(&index) = order.iter().find(|&&i| !gpus[i].has(chosen)) {
        return Err(match backend {
            Some(backend) => OpenError::WrongBackend { index, backend },
            None => OpenError::Mixed {
                first,
                other: index,
            },
        });
    }
    order
        .into_iter()
        .filter_map(|i| gpus[i].take(chosen))
        .map(|a| Ok(Arc::from(a.open(DeviceRequest::default())?)))
        .collect()
}

/// Adds each hardware Vulkan adapter to the gpu with its PCI address, or as
/// a new gpu when no other backend reaches it.
#[cfg(feature = "vulkan")]
fn add_vulkan(gpus: &mut Vec<Slot>) {
    use zengpu::hal::DeviceType;

    let Ok(inst) = VulkanInstance::new() else {
        return;
    };
    for a in inst.vulkan_adapters() {
        if a.info().device_type == DeviceType::Cpu {
            continue;
        }
        let pci = a.pci_bus_id();
        let adapter: Box<dyn GpuAdapter> = Box::new(a);
        match gpus.iter_mut().find(|g| pci.is_some() && g.pci == pci) {
            Some(g) => g.adapters.push((Backend::Vulkan, adapter)),
            None => gpus.push(Slot {
                pci,
                adapters: vec![(Backend::Vulkan, adapter)],
            }),
        }
    }
}

#[cfg(test)]
pub(crate) type TestGpu = (PathBuf, Vec<Arc<dyn GpuDevice>>, MutexGuard<'static, ()>);
#[cfg(test)]
pub(crate) type TestDevices = (Vec<Arc<dyn GpuDevice>>, MutexGuard<'static, ()>);

/// A test model under `$ZETNA_MODELS` (default `~/.lmstudio/models`), the
/// devices to run it on and a lock that keeps GPU tests from sharing VRAM,
/// or `None` to skip; with `ZETNA_REQUIRE_GPU` set a missing model or
/// device fails the test instead.
#[cfg(test)]
pub(crate) fn test_setup(model: &str) -> Option<TestGpu> {
    let require = env::var_os("ZETNA_REQUIRE_GPU").is_some();
    let path = test_models().map(|r| r.join(model)).filter(|p| p.exists());
    match (path, test_devices()) {
        (Some(path), Some((devices, lock))) => Some((path, devices, lock)),
        _ if require => panic!("ZETNA_REQUIRE_GPU: no model {model} or no gpu"),
        _ => None,
    }
}

/// The first device of each backend built in, HIP, CUDA then Vulkan, with the
/// test gpu lock held.
#[cfg(test)]
pub(crate) fn test_backends() -> (Vec<Arc<dyn GpuDevice>>, MutexGuard<'static, ()>) {
    let lock = TEST_GPU.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg_attr(
        not(any(feature = "hip", feature = "cuda", feature = "vulkan")),
        allow(unused_mut)
    )]
    let mut out: Vec<Arc<dyn GpuDevice>> = Vec::new();
    let mut open = |adapter: Option<Box<dyn GpuAdapter>>| {
        if let Some(d) = adapter.and_then(|a| a.open(DeviceRequest::default()).ok()) {
            out.push(Arc::from(d));
        }
    };
    #[cfg(feature = "hip")]
    open(
        HipInstance::with_wait(WAIT)
            .ok()
            .and_then(|i| i.enumerate_adapters().into_iter().next()),
    );
    #[cfg(feature = "cuda")]
    open(
        CudaInstance::with_wait(WAIT)
            .enumerate_adapters()
            .into_iter()
            .next(),
    );
    #[cfg(feature = "vulkan")]
    open(
        VulkanInstance::new()
            .ok()
            .and_then(|i| i.request_adapter(AdapterRequest::default())),
    );
    drop(open);
    (out, lock)
}

#[cfg(test)]
static TEST_GPU: Mutex<()> = Mutex::new(());

/// The devices to run a GPU test on and the lock of `test_setup`, or `None`
/// with no device.
#[cfg(test)]
pub(crate) fn test_devices() -> Option<TestDevices> {
    let lock = TEST_GPU.lock().unwrap_or_else(|e| e.into_inner());
    let devices = open_devices().unwrap_or_default();
    (!devices.is_empty()).then_some((devices, lock))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::plan::{Gpu, Kernels, PART_FLOATS, Plan, QUANTS, Weight};
    use super::*;
    use crate::gguf::GgufFile;
    use crate::quant::dequantize;
    use crate::reference::{CpuModel, HybridCpuModel, log_softmax};
    use crate::tokenizer::Tokenizer;

    #[test]
    fn matches_cpu_reference_on_qwen3() {
        let Some((path, devices, _gpu)) =
            test_setup("lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf")
        else {
            return;
        };
        let device = devices[0].clone();
        let g = GgufFile::open(&path).unwrap();
        let mut gpu = Engine::load(&[device], &g, 1024, 1, None, HeadGpu::Auto).unwrap();
        let mut cpu = CpuModel::load(&g).unwrap();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("recorded/reference");
        let fixture = fs::read_to_string(dir.join("qwen3-0.6b.txt")).unwrap();
        let prompt: Vec<u32> = fixture
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .skip(1)
            .map(|t| t.parse().unwrap())
            .collect();
        let close = |a: &[f32], b: &[f32]| {
            let (a, b) = (log_softmax(a), log_softmax(b));
            a.iter()
                .zip(&b)
                .filter(|(_, b)| **b > -10.0)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        let prompt = prompt.repeat(8);
        let mut want = Vec::new();
        for &t in &prompt {
            want = cpu.step(t);
        }
        let got = gpu.forward(&prompt).unwrap();
        let worst = close(&got, &want);
        assert!(worst < 0.05, "prefill logprob off by {worst}");
        let mut next = prompt[0];
        for i in 0..4 {
            let (got, want) = (gpu.forward(&[next]).unwrap(), cpu.step(next));
            let worst = close(&got, &want);
            assert!(worst < 0.05, "decode {i}: logprob off by {worst}");
            next = (0..want.len())
                .max_by(|&a, &b| want[a].total_cmp(&want[b]))
                .unwrap() as u32;
        }
    }

    #[test]
    fn qwen3moe_next_token_matches_llama_server() {
        let Some((path, devices, _gpu)) = test_setup(
            "lmstudio-community/Qwen3-30B-A3B-Thinking-2507-GGUF/Qwen3-30B-A3B-Thinking-2507-Q4_K_M.gguf",
        ) else {
            return;
        };
        let g = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let ids = tok.encode("The capital of France is", false);
        let mut m = Engine::load(&devices, &g, 256, 1, None, HeadGpu::Auto).unwrap();
        let lp = log_softmax(&m.forward(&ids).unwrap());
        let top = (0..lp.len())
            .max_by(|&a, &b| lp[a].total_cmp(&lp[b]))
            .unwrap();
        assert_eq!(top, 12095);
        assert!((lp[12095] + 0.3835).abs() < 0.15, "logprob {}", lp[12095]);
    }

    #[test]
    fn kv8_tracks_kv16_on_qwen3() {
        let Some((path, devices, _gpu)) =
            test_setup("lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf")
        else {
            return;
        };
        let g = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let src =
            fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/gguf/mod.rs"))
                .unwrap();
        let ids = tok.encode(&src.chars().take(2400).collect::<String>(), false);
        let mut f16 = Engine::load(&devices, &g, 2048, 1, None, HeadGpu::Auto).unwrap();
        let mut q8 =
            Engine::load_format(&devices, &g, 2048, 1, None, HeadGpu::Auto, KvFormat::Q8).unwrap();
        let (a, b) = (f16.forward(&ids).unwrap(), q8.forward(&ids).unwrap());
        let top = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap();
        let (la, lb) = (log_softmax(&a), log_softmax(&b));
        let mean = la.iter().zip(&lb).map(|(a, b)| (a - b).abs()).sum::<f32>() / la.len() as f32;
        assert_eq!(top(&a), top(&b));
        assert!(mean < 0.15, "kv8 logprob off by {mean} on average");
    }

    #[test]
    fn kv4_tracks_kv16_on_qwen3() {
        let Some((path, devices, _gpu)) =
            test_setup("lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf")
        else {
            return;
        };
        let g = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let src =
            fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/gguf/mod.rs"))
                .unwrap();
        let ids = tok.encode(&src.chars().take(2400).collect::<String>(), false);
        let mut f16 = Engine::load(&devices, &g, 2048, 1, None, HeadGpu::Auto).unwrap();
        let mut q4 =
            Engine::load_format(&devices, &g, 2048, 1, None, HeadGpu::Auto, KvFormat::K8V4)
                .unwrap();
        let top = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap();
        let (mut a, mut b) = (f16.forward(&ids).unwrap(), q4.forward(&ids).unwrap());
        let (mut sum, mut agree) = (0f32, 0);
        for _ in 0..16 {
            let (la, lb) = (log_softmax(&a), log_softmax(&b));
            sum += la.iter().zip(&lb).map(|(a, b)| (a - b).abs()).sum::<f32>() / la.len() as f32;
            agree += usize::from(top(&a) == top(&b));
            let next = top(&a) as u32;
            (a, b) = (f16.forward(&[next]).unwrap(), q4.forward(&[next]).unwrap());
        }
        let mean = sum / 16.0;
        assert!(agree >= 14, "kv4 top-1 agreed on {agree} of 16");
        assert!(mean < 0.35, "kv4 logprob off by {mean} on average");
    }

    #[test]
    fn quant_gemv_matches_cpu_dequant() {
        let Some((path, devices, _gpu)) =
            test_setup("unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q5_K_M.gguf")
        else {
            return;
        };
        let device = devices[0].clone();
        let mut gpu = Gpu::new(device);
        let k = Kernels::new(&mut gpu, &QUANTS.map(|q| q.0), &[]).unwrap();
        let g = GgufFile::open(&path).unwrap();
        for (ty, name) in QUANTS {
            let t = g
                .tensors
                .iter()
                .find(|t| t.ty == ty && t.dims.len() == 2 && t.dims[1] >= 64)
                .unwrap();
            let (cols, rows) = (t.dims[0] as usize, 64usize);
            let row_bytes = (t.size / t.dims[1]) as usize;
            let mut raw = vec![0u8; t.size as usize];
            g.read_tensor(t, &mut raw).unwrap();
            raw.truncate(rows * row_bytes);
            let mut w = vec![0f32; rows * cols];
            dequantize(ty, &raw, &mut w).unwrap();
            raw.resize(raw.len().next_multiple_of(4), 0);
            let wb = gpu.buffer(raw.len()).unwrap();
            gpu.device.write_buffer(wb, 0, &raw).unwrap();
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5)
                .collect();
            let xb = gpu.buffer(cols * 4).unwrap();
            gpu.device
                .write_buffer(
                    xb,
                    0,
                    &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                )
                .unwrap();
            let yb = gpu.buffer(rows * 4).unwrap();
            let wide_n = MAX_ROWS + 1;
            let xn: Vec<u8> = (0..wide_n)
                .flat_map(|_| x.iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            let xnb = gpu.buffer(xn.len()).unwrap();
            gpu.device.write_buffer(xnb, 0, &xn).unwrap();
            let y3b = gpu.buffer(3 * rows * 4).unwrap();
            let ynb = gpu.buffer(wide_n * rows * 4).unwrap();
            let y12b = gpu.buffer(12 * rows * 4).unwrap();
            let half = gpu.buffer(wide_n * cols * 2).unwrap();
            let part = gpu.buffer(PART_FLOATS as usize * 4).unwrap();
            let w8 = Weight { buf: wb, ty };
            let (r32, c32) = (rows as u32, cols as u32);
            for (n, y) in [(1, yb), (3, y3b), (12, y12b), (wide_n, ynb)] {
                let mut p = Plan::new(&k, n as u32);
                p.half = Some(half);
                p.part = Some(part);
                p.matmul(w8, if n == 1 { xb } else { xnb }, y, r32, c32);
                gpu.submit(&p.ops).unwrap();
            }
            let got = gpu.read_f32(yb, rows).unwrap();
            let got3 = gpu.read_f32(y3b, 3 * rows).unwrap();
            let gotn = gpu.read_f32(ynb, wide_n * rows).unwrap();
            let got12 = gpu.read_f32(y12b, 12 * rows).unwrap();
            for r in 0..rows {
                let want: f32 = w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum();
                assert!(
                    (got[r] - want).abs() <= 2e-2 * want.abs().max(1.0),
                    "{name} row {r}: {} vs {want}",
                    got[r]
                );
                let few = got3[2 * rows + r];
                assert!(
                    (few - want).abs() <= 2e-2 * want.abs().max(1.0),
                    "{name} rows gemv row {r}: {few} vs {want}"
                );
                let mid = got12[11 * rows + r];
                assert!(
                    (mid - want).abs() <= 2e-2 * want.abs().max(1.0),
                    "{name} wmma gemv row {r}: {mid} vs {want}"
                );
                let wide = gotn[(wide_n - 1) * rows + r];
                assert!(
                    (wide - want).abs() <= 2e-2 * want.abs().max(1.0),
                    "{name} gemm row {r}: {wide} vs {want}"
                );
            }
        }
    }

    #[test]
    fn gemma4_greedy_matches_llama_cpp() {
        let Some((path, devices, _gpu)) =
            test_setup("lmstudio-community/gemma-4-31B-it-GGUF/gemma-4-31B-it-Q4_K_M.gguf")
        else {
            return;
        };
        let g = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let text = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("recorded/prompts/rust-module.txt"),
        )
        .unwrap();
        let ids = tok.encode(
            &format!("{text}\n\nIn one sentence, this Rust module"),
            false,
        );
        let want = [
            4728, 496, 18544, 531, 1932, 532, 11299, 667, 26943, 236811, 568, 67478, 236772, 46603,
            93275, 36353, 236768, 5734, 236764, 61872, 28436, 532, 18441, 1938,
        ];
        let mut m = Engine::load(&devices, &g, 4096, 1, None, HeadGpu::Auto).unwrap();
        let (last, head) = ids.split_last().unwrap();
        m.prefill(0, head).unwrap();
        let mut next = *last;
        let mut got = Vec::new();
        for _ in 0..want.len() {
            next = m.decode(&[(0, next)], false).unwrap().next[0];
            got.push(next);
        }
        assert_eq!(got, want);
    }

    #[test]
    fn hybrid_matches_cpu_reference_on_qwen35() {
        let Some((path, devices, _gpu)) =
            test_setup("lmstudio-community/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf")
        else {
            return;
        };
        let device = devices[0].clone();
        let g = GgufFile::open(&path).unwrap();
        let mut gpu = Engine::load(&[device], &g, 1024, 1, None, HeadGpu::Auto).unwrap();
        let mut cpu = HybridCpuModel::load(&g).unwrap();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("recorded/reference");
        let fixture = fs::read_to_string(dir.join("qwen3.5-0.8b.txt")).unwrap();
        let prompt: Vec<u32> = fixture
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .skip(1)
            .map(|t| t.parse().unwrap())
            .collect();
        let prompt = prompt.repeat(8);
        let close = |a: &[f32], b: &[f32]| {
            let (a, b) = (log_softmax(a), log_softmax(b));
            a.iter()
                .zip(&b)
                .filter(|(_, b)| **b > -10.0)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        let mut want = Vec::new();
        for &t in &prompt {
            want = cpu.step(t);
        }
        let worst = close(&gpu.forward(&prompt).unwrap(), &want);
        assert!(worst < 0.05, "prefill logprob off by {worst}");
        let mut next = prompt[0];
        for i in 0..4 {
            let (got, want) = (gpu.forward(&[next]).unwrap(), cpu.step(next));
            let worst = close(&got, &want);
            assert!(worst < 0.05, "decode {i}: logprob off by {worst}");
            next = (0..want.len())
                .max_by(|&a, &b| want[a].total_cmp(&want[b]))
                .unwrap() as u32;
        }
    }
}
