//! `zetna device`: one entry per physical GPU, numbered as `--device`
//! takes them, with the backends each one has.

use serde_json::{Value, json};
#[cfg(any(feature = "hip", feature = "cuda"))]
use zengpu_hal::GpuInstance;
#[cfg(feature = "hip")]
use zengpu_hip::version::GfxFamily;

use super::human;

/// Memory held by others past which the listing calls it out.
const OTHERS_NOTE: u64 = 1 << 30;

/// What one backend can do in this build on this machine.
struct BackendState {
    name: &'static str,
    state: &'static str,
    detail: String,
}

struct Compute {
    cus: u32,
    wgps: Option<u32>,
    clock_mhz: u32,
    wave: u32,
    wmma: bool,
    tflops: Option<f64>,
}

struct Gpu {
    name: String,
    arch: Option<(String, &'static str)>,
    pci: Option<String>,
    memory: Option<(u64, Option<u64>)>,
    compute: Option<Compute>,
    hip: Option<&'static str>,
    cuda: bool,
    vulkan: bool,
}

impl Gpu {
    fn ready(&self) -> Option<&'static str> {
        if self.hip.is_some() {
            Some("hip")
        } else if self.cuda {
            Some("cuda")
        } else {
            None
        }
    }

    fn backends(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(h) = self.hip {
            out.push(format!("hip {h}"));
        }
        if self.cuda {
            out.push("cuda ready".to_string());
        }
        if self.vulkan {
            out.push("vulkan detected, kernels not ported".to_string());
        }
        out
    }

    fn free(&self) -> Option<u64> {
        self.memory.and_then(|(_, free)| free)
    }
}

struct VulkanGpu {
    name: String,
    pci: Option<String>,
    memory: Option<(u64, Option<u64>)>,
}

#[derive(Default)]
struct Listing {
    backends: Vec<BackendState>,
    gpus: Vec<Gpu>,
    software: Vec<String>,
}

pub fn run(json: bool) {
    let listing = probe();
    if json {
        println!("{:#}", to_json(&listing));
    } else {
        print_text(&listing);
    }
}

fn probe() -> Listing {
    let mut l = Listing::default();
    let vulkan = vulkan(&mut l);
    hip(&mut l);
    cuda(&mut l);
    for v in vulkan {
        let matched = v
            .pci
            .as_ref()
            .and_then(|p| l.gpus.iter_mut().find(|g| g.pci.as_ref() == Some(p)));
        match matched {
            Some(g) => g.vulkan = true,
            None => l.gpus.push(Gpu {
                name: v.name,
                arch: None,
                pci: v.pci,
                memory: v.memory,
                compute: None,
                hip: None,
                cuda: false,
                vulkan: true,
            }),
        }
    }
    let order = |name| match name {
        "hip" => 0,
        "vulkan" => 1,
        _ => 2,
    };
    l.backends.sort_by_key(|b| order(b.name));
    l
}

/// The backend and gpu indices `run` and `serve` open without flags, and
/// their free memory.
fn default_pick(l: &Listing) -> Option<(&'static str, Vec<usize>, u64)> {
    let backend = l.gpus.iter().find_map(Gpu::ready)?;
    let picked: Vec<usize> = (0..l.gpus.len())
        .filter(|&i| l.gpus[i].ready() == Some(backend))
        .collect();
    let free = picked.iter().filter_map(|&i| l.gpus[i].free()).sum();
    Some((backend, picked, free))
}

fn print_text(l: &Listing) {
    for b in &l.backends {
        let line = format!("{:<7} {:<10} {}", b.name, b.state, b.detail);
        println!("{}", line.trim_end());
    }
    let arch_text = |g: &Gpu| {
        g.arch
            .as_ref()
            .map(|(gfx, family)| format!("{gfx} {family}"))
            .unwrap_or_default()
    };
    let name_w = l.gpus.iter().map(|g| g.name.len()).max().unwrap_or(0);
    let arch_w = l.gpus.iter().map(|g| arch_text(g).len()).max().unwrap_or(0);
    for (i, g) in l.gpus.iter().enumerate() {
        let pci = g
            .pci
            .as_ref()
            .map(|p| format!("pci {p}"))
            .unwrap_or_default();
        let head = format!(
            "[{i}] {:<name_w$}  {:<arch_w$}  {pci}",
            g.name,
            arch_text(g)
        );
        println!("{}", head.trim_end());
        if let Some((total, free)) = g.memory {
            let mut line = format!("    memory {}", human(total));
            if let Some(free) = free {
                line.push_str(&format!(", {} free", human(free)));
                let used = total.saturating_sub(free);
                if used >= OTHERS_NOTE {
                    line.push_str(&format!(", {} used by other processes", human(used)));
                }
            }
            println!("{line}");
        }
        if let Some(c) = &g.compute {
            let units = match c.wgps {
                Some(w) => format!("{w} WGPs ({} CUs)", c.cus),
                None => format!("{} CUs", c.cus),
            };
            let mut line = format!("    {units} @ {} MHz, wave{}", c.clock_mhz, c.wave);
            if c.wmma {
                line.push_str(", wmma");
            }
            if let Some(t) = c.tflops {
                line.push_str(&format!(", {t:.1} f16 matrix TFLOPS est."));
            }
            println!("{line}");
        }
        println!("    backends: {}", g.backends().join(", "));
    }
    for s in &l.software {
        println!("software: {s} (vulkan, not numbered)");
    }
    match default_pick(l) {
        Some((backend, picked, free)) => {
            let list: Vec<String> = picked.iter().map(usize::to_string).collect();
            println!(
                "default: --backend {backend} --device {} ({} gpu{}, {} free)",
                list.join(","),
                picked.len(),
                if picked.len() == 1 { "" } else { "s" },
                human(free)
            );
        }
        None => println!("default: none, no gpu has a ready backend"),
    }
}

fn to_json(l: &Listing) -> Value {
    let backends: Vec<Value> = l
        .backends
        .iter()
        .map(|b| json!({"name": b.name, "state": b.state, "detail": b.detail}))
        .collect();
    let gpus: Vec<Value> = l
        .gpus
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let (total, free) = g.memory.map_or((None, None), |(t, f)| (Some(t), f));
            let c = g.compute.as_ref();
            json!({
                "index": i,
                "name": g.name,
                "arch": g.arch.as_ref().map(|a| &a.0),
                "family": g.arch.as_ref().map(|a| a.1),
                "pci": g.pci,
                "memory_total": total,
                "memory_free": free,
                "memory_used_by_others": total.zip(free).map(|(t, f)| t.saturating_sub(f)),
                "compute_units": c.map(|c| c.cus),
                "wgps": c.and_then(|c| c.wgps),
                "clock_mhz": c.map(|c| c.clock_mhz),
                "wave_size": c.map(|c| c.wave),
                "wmma": c.map(|c| c.wmma),
                "f16_matrix_tflops_est": c.and_then(|c| c.tflops),
                "backends": {
                    "hip": g.hip,
                    "cuda": g.cuda.then_some("ready"),
                    "vulkan": g.vulkan.then_some("not ported"),
                },
            })
        })
        .collect();
    let default = default_pick(l).map(|(backend, devices, free)| {
        json!({"backend": backend, "devices": devices, "memory_free": free})
    });
    json!({
        "backends": backends,
        "gpus": gpus,
        "software": l.software,
        "default": default,
    })
}

/// Dense f16 matrix FLOPs per CU per clock, from AMD's published peaks.
#[cfg(feature = "hip")]
fn matrix_rate(family: GfxFamily) -> Option<u32> {
    match family {
        GfxFamily::Rdna3 | GfxFamily::Rdna3p5 => Some(512),
        GfxFamily::Rdna4 | GfxFamily::Cdna1 | GfxFamily::Cdna2 => Some(1024),
        GfxFamily::Cdna3 => Some(2048),
        _ => None,
    }
}

#[cfg(feature = "hip")]
fn hip(l: &mut Listing) {
    use zengpu_hip::HipInstance;
    use zengpu_hip::version::{COMPILE_ROCM_MAJOR, COMPILE_ROCM_MINOR};

    let built = format!("built against {COMPILE_ROCM_MAJOR}.{COMPILE_ROCM_MINOR}");
    let instance = HipInstance::new();
    let first = instance.as_ref().map(|i| i.device_infos().first());
    let (state, detail) = match &first {
        Err(e) => ("missing", e.to_string()),
        Ok(None) => ("no gpus", format!("runtime loaded, {built}")),
        Ok(Some(f)) => (
            "ready",
            format!("ROCm runtime {}, {built}", f.capabilities.runtime_rocm),
        ),
    };
    l.backends.push(BackendState {
        name: "hip",
        state,
        detail,
    });
    let Ok(instance) = instance else {
        return;
    };
    let adapters = instance.enumerate_adapters();
    for (i, info) in instance.device_infos().iter().enumerate() {
        let caps = &info.capabilities;
        let budget = adapters
            .get(i)
            .and_then(|a| a.open(Default::default()).ok())
            .and_then(|d| d.memory_budget());
        let memory = match budget {
            Some(b) => (b.device_local, Some(b.budget)),
            None => (info.total_mem as u64, None),
        };
        let (cus, wgps) = if caps.wgp_default {
            (info.cu_count * 2, Some(info.cu_count))
        } else {
            (info.cu_count, None)
        };
        let tflops = matrix_rate(info.gfx_family)
            .map(|r| cus as f64 * info.clock_mhz as f64 * r as f64 / 1e6)
            .filter(|&t| t > 0.0);
        l.gpus.push(Gpu {
            name: info.name.clone(),
            arch: Some((info.gfx_target.clone(), info.gfx_family.name())),
            pci: (!info.pci_bus_id.is_empty()).then(|| info.pci_bus_id.clone()),
            memory: Some(memory),
            compute: Some(Compute {
                cus,
                wgps,
                clock_mhz: info.clock_mhz,
                wave: info.wave_size,
                wmma: caps.wmma,
                tflops,
            }),
            hip: Some(if caps.target_supported() {
                "ready"
            } else {
                "needs newer ROCm"
            }),
            cuda: false,
            vulkan: false,
        });
    }
}

#[cfg(not(feature = "hip"))]
fn hip(l: &mut Listing) {
    l.backends.push(BackendState {
        name: "hip",
        state: "not built",
        detail: String::new(),
    });
}

#[cfg(feature = "cuda")]
fn cuda(l: &mut Listing) {
    use zengpu_cuda::CudaInstance;

    let adapters = CudaInstance::new().enumerate_adapters();
    let (state, detail) = if adapters.is_empty() {
        ("no gpus", "driver missing or no NVIDIA GPU".to_string())
    } else {
        ("ready", String::new())
    };
    l.backends.push(BackendState {
        name: "cuda",
        state,
        detail,
    });
    for a in &adapters {
        let memory = a
            .open(Default::default())
            .ok()
            .and_then(|d| d.memory_budget())
            .map(|b| (b.device_local, Some(b.budget)));
        l.gpus.push(Gpu {
            name: a.info().name.clone(),
            arch: None,
            pci: None,
            memory,
            compute: None,
            hip: None,
            cuda: true,
            vulkan: false,
        });
    }
}

#[cfg(not(feature = "cuda"))]
fn cuda(l: &mut Listing) {
    l.backends.push(BackendState {
        name: "cuda",
        state: "not built",
        detail: String::new(),
    });
}

/// Probes Vulkan adapters, before HIP starts any threads; software
/// adapters go to `l.software`.
#[cfg(feature = "vulkan")]
fn vulkan(l: &mut Listing) -> Vec<VulkanGpu> {
    use std::env;

    use zengpu_hal::{DeviceType, GpuAdapter};
    use zengpu_vulkan::VulkanInstance;

    const QUIET: &str = "MESA_VK_IGNORE_CONFORMANCE_WARNING";
    if env::var_os(QUIET).is_none() {
        // SAFETY: `zetna device` runs on one thread and has not loaded HIP
        // or Vulkan yet, so nothing reads the environment concurrently.
        unsafe { env::set_var(QUIET, "1") };
    }
    let instance = match VulkanInstance::new() {
        Ok(i) => i,
        Err(e) => {
            l.backends.push(BackendState {
                name: "vulkan",
                state: "missing",
                detail: e.to_string(),
            });
            return Vec::new();
        }
    };
    let mut drivers: Vec<String> = Vec::new();
    let mut gpus = Vec::new();
    for a in instance.vulkan_adapters() {
        let info = a.info();
        if info.device_type == DeviceType::Cpu {
            l.software.push(info.name.clone());
            continue;
        }
        if let Some((name, version)) = a.driver() {
            let d = format!("{name} {version}");
            if !drivers.contains(&d) {
                drivers.push(d);
            }
        }
        let memory = a
            .open(Default::default())
            .ok()
            .and_then(|d| d.memory_budget())
            .map(|b| (b.device_local, Some(b.budget)));
        gpus.push(VulkanGpu {
            name: info.name.clone(),
            pci: a.pci_bus_id(),
            memory,
        });
    }
    let (state, detail) = if gpus.is_empty() {
        ("no gpus", String::new())
    } else {
        (
            "detected",
            format!("{}, zetna kernels not ported", drivers.join(", ")),
        )
    };
    l.backends.push(BackendState {
        name: "vulkan",
        state,
        detail,
    });
    gpus
}

#[cfg(not(feature = "vulkan"))]
fn vulkan(l: &mut Listing) -> Vec<VulkanGpu> {
    l.backends.push(BackendState {
        name: "vulkan",
        state: "not built",
        detail: String::new(),
    });
    Vec::new()
}
