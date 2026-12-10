//! ZSL kernels by the layer that launches them, and the native HIP source.

mod attention;
mod deltanet;
mod gemm;
mod head;
mod hyper;
mod moe;
mod norm;
mod ple;

pub(super) use attention::*;
pub(super) use deltanet::*;
pub(super) use gemm::*;
pub(super) use head::*;
pub(super) use hyper::*;
pub(super) use moe::*;
pub(super) use norm::*;
pub(super) use ple::*;

pub(in crate::gpu) const HIP: &str = concat!(
    include_str!("../../../kernels/hip/common.hip"),
    include_str!("../../../kernels/hip/quant.hip"),
    include_str!("../../../kernels/hip/attention.hip"),
    include_str!("../../../kernels/hip/deltanet.hip"),
    include_str!("../../../kernels/hip/ops.hip"),
    include_str!("../../../kernels/hip/moe.hip"),
    include_str!("../../../kernels/hip/qsa.hip"),
);
