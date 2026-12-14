//! ZSL kernels by the layer that launches them, and the native HIP source.

mod attention;
mod deltanet;
mod flash;
mod gemm;
mod head;
mod hyper;
mod int8;
mod moe;
mod norm;
mod ops;
mod ple;
mod qsa;
mod quant;

pub(super) use attention::*;
pub(super) use deltanet::*;
pub(super) use flash::*;
pub(super) use gemm::*;
pub(super) use head::*;
pub(super) use hyper::*;
pub(super) use int8::*;
pub(super) use moe::*;
pub(super) use norm::*;
pub(super) use ops::*;
pub(super) use ple::*;
pub(super) use qsa::*;
pub(super) use quant::*;

pub(in crate::gpu) const HIP: &str = concat!(
    include_str!("../../../kernels/hip/common.hip"),
    include_str!("../../../kernels/hip/quant.hip"),
    include_str!("../../../kernels/hip/attention.hip"),
    include_str!("../../../kernels/hip/ops.hip"),
    include_str!("../../../kernels/hip/moe.hip"),
    include_str!("../../../kernels/hip/qsa.hip"),
);
