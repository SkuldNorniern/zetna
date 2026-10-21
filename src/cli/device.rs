#[cfg(any(feature = "gpu", feature = "vulkan"))]
use zengpu_hal::GpuInstance;

#[cfg(any(feature = "gpu", feature = "vulkan"))]
use super::human;

pub fn run() {
    let found = {
        #[cfg(feature = "hip")]
        let hip = hip();
        #[cfg(not(feature = "hip"))]
        let hip = 0;
        #[cfg(feature = "cuda")]
        let cuda = cuda();
        #[cfg(not(feature = "cuda"))]
        let cuda = 0;
        hip + cuda
    };
    if found == 0 {
        println!("no usable GPU found (built backends: {})", backends());
    }
    #[cfg(feature = "vulkan")]
    vulkan();
    if found > 0 {
        println!("--device takes the [N] indices above");
    }
}

/// Lists Vulkan adapters so users see them detected; zetna's kernels are
/// HIP C++ and do not run on Vulkan yet.
#[cfg(feature = "vulkan")]
fn vulkan() {
    use zengpu_hal::DeviceType;
    use zengpu_vulkan::VulkanInstance;

    let instance = match VulkanInstance::new() {
        Ok(i) => i,
        Err(e) => {
            println!("vulkan: unavailable: {e}");
            return;
        }
    };
    let adapters = instance.enumerate_adapters();
    if adapters.is_empty() {
        println!("vulkan: no adapters");
    }
    for a in &adapters {
        let info = a.info();
        let kind = match info.device_type {
            DeviceType::Cpu => " (cpu)",
            DeviceType::Integrated => " (integrated)",
            _ => "",
        };
        let memory = a
            .open(Default::default())
            .ok()
            .and_then(|d| d.memory_budget())
            .map(|b| format!(", {}", human(b.device_local)))
            .unwrap_or_default();
        println!(
            "vulkan: {}{kind}{memory}, detected, zetna kernels not ported yet",
            info.name
        );
    }
}

fn backends() -> &'static str {
    match (cfg!(feature = "hip"), cfg!(feature = "cuda")) {
        (true, true) => "hip, cuda",
        (true, false) => "hip",
        (false, true) => "cuda",
        (false, false) => "none",
    }
}

#[cfg(feature = "cuda")]
fn cuda() -> usize {
    use zengpu_cuda::CudaInstance;

    let adapters = CudaInstance::new().enumerate_adapters();
    if adapters.is_empty() {
        println!("cuda: no devices (driver missing or no NVIDIA GPU)");
        return 0;
    }
    println!("cuda: {} device(s)", adapters.len());
    for (i, a) in adapters.iter().enumerate() {
        println!("  [{i}] {}", a.info().name);
        if let Some(b) = a
            .open(Default::default())
            .ok()
            .and_then(|d| d.memory_budget())
        {
            println!(
                "      memory {} total, {} free for zetna",
                human(b.device_local),
                human(b.budget)
            );
        }
    }
    adapters.len()
}

#[cfg(feature = "hip")]
fn hip() -> usize {
    use zengpu_hip::HipInstance;
    use zengpu_hip::version::{COMPILE_ROCM_MAJOR, COMPILE_ROCM_MINOR};

    let instance = match HipInstance::new() {
        Ok(i) => i,
        Err(e) => {
            println!("hip: unavailable: {e}");
            return 0;
        }
    };
    let infos = instance.device_infos();
    let Some(first) = infos.first() else {
        println!("hip: runtime loaded, no devices");
        return 0;
    };
    println!(
        "hip: ROCm runtime {}, built against {COMPILE_ROCM_MAJOR}.{COMPILE_ROCM_MINOR}, {} device(s)",
        first.capabilities.runtime_rocm,
        infos.len()
    );
    let adapters = instance.enumerate_adapters();
    for (i, info) in infos.iter().enumerate() {
        let caps = &info.capabilities;
        let units = if caps.wgp_default {
            format!("{} WGPs ({} CUs)", info.cu_count, info.cu_count * 2)
        } else {
            format!("{} CUs", info.cu_count)
        };
        println!(
            "  [{}] {} ({} {}), {units} @ {} MHz, wave{}{}",
            info.ordinal,
            info.name,
            info.gfx_target,
            caps.gfx_family.name(),
            info.clock_mhz,
            info.wave_size,
            if info.integrated { ", integrated" } else { "" }
        );
        let budget = adapters
            .get(i)
            .and_then(|a| a.open(Default::default()).ok())
            .and_then(|d| d.memory_budget());
        match budget {
            Some(b) => println!(
                "      memory {} total, {} free for zetna",
                human(b.device_local),
                human(b.budget)
            ),
            None => println!("      memory {} total", human(info.total_mem as u64)),
        }
        println!(
            "      wmma {}, compile target {}",
            if caps.wmma { "yes" } else { "no" },
            if caps.target_supported() {
                "supported"
            } else {
                "needs newer ROCm"
            }
        );
    }
    infos.len()
}
