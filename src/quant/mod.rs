mod dot;
mod half;
mod iq3;

use std::{error, fmt};

use crate::gguf::GgmlType;

pub use dot::{Q8Row, fast as fast_matvec, matmul, matvec};
pub use half::{bf16_to_f32, f16_to_f32};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    Unsupported(GgmlType),
    Length {
        ty: GgmlType,
        bytes: usize,
        out: usize,
    },
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuantError::Unsupported(ty) => write!(f, "no dequantizer for {ty}"),
            QuantError::Length { ty, bytes, out } => {
                write!(f, "{bytes} bytes of {ty} do not decode into {out} values")
            }
        }
    }
}

impl error::Error for QuantError {}

pub fn supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q8_0
            | GgmlType::Q5_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Nl
            | GgmlType::Iq4Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
    )
}

pub fn dequantize(ty: GgmlType, bytes: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    if !supported(ty) {
        return Err(QuantError::Unsupported(ty));
    }
    let (elems, size) = (ty.block_elems() as usize, ty.block_bytes() as usize);
    if !bytes.len().is_multiple_of(size) || bytes.len() / size * elems != out.len() {
        return Err(QuantError::Length {
            ty,
            bytes: bytes.len(),
            out: out.len(),
        });
    }
    let block: fn(&[u8], &mut [f32]) = match ty {
        GgmlType::F32 => |b, y| y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        GgmlType::F16 => |b, y| y[0] = f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        GgmlType::Bf16 => |b, y| y[0] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        GgmlType::Q8_0 => q8_0,
        GgmlType::Q5_0 => q5_0,
        GgmlType::Q4K => q4_k,
        GgmlType::Q5K => q5_k,
        GgmlType::Q6K => q6_k,
        GgmlType::Iq4Nl => iq4_nl,
        GgmlType::Iq3Xxs => iq3::iq3_xxs,
        GgmlType::Iq3S => iq3::iq3_s,
        _ => iq4_xs,
    };
    for (b, y) in bytes.chunks_exact(size).zip(out.chunks_exact_mut(elems)) {
        block(b, y);
    }
    Ok(())
}

fn f16_at(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// `d: f16, qs: [i8; 32]`.
fn q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for (y, &q) in y.iter_mut().zip(&b[2..34]) {
        *y = d * f32::from(q as i8);
    }
}

/// `d: f16, qh: u32, qs: [u8; 16]`: low nibbles are elements 0..16, high nibbles 16..32.
fn q5_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    for (j, &q) in b[6..22].iter().enumerate() {
        let lo = (q & 0xF) | (((qh >> j) & 1) as u8) << 4;
        let hi = (q >> 4) | (((qh >> (j + 16)) & 1) as u8) << 4;
        y[j] = d * f32::from(i16::from(lo) - 16);
        y[j + 16] = d * f32::from(i16::from(hi) - 16);
    }
}

fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    let (sc, m) = if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    };
    (f32::from(sc), f32::from(m))
}

/// `d: f16, dmin: f16, scales: [u8; 12], qs: [u8; 128]`.
fn q4_k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
    let scales = &b[4..16];
    let qs = &b[16..144];
    for (chunk, (q, y)) in qs
        .as_chunks::<32>()
        .0
        .iter()
        .zip(y.as_chunks_mut::<64>().0.iter_mut())
        .enumerate()
    {
        let (sc1, m1) = scale_min_k4(2 * chunk, scales);
        let (sc2, m2) = scale_min_k4(2 * chunk + 1, scales);
        for l in 0..32 {
            y[l] = d * sc1 * f32::from(q[l] & 0xF) - dmin * m1;
            y[l + 32] = d * sc2 * f32::from(q[l] >> 4) - dmin * m2;
        }
    }
}

/// `d: f16, dmin: f16, scales: [u8; 12], qh: [u8; 32], qs: [u8; 128]`.
fn q5_k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    for (chunk, (q, y)) in qs
        .as_chunks::<32>()
        .0
        .iter()
        .zip(y.as_chunks_mut::<64>().0.iter_mut())
        .enumerate()
    {
        let (sc1, m1) = scale_min_k4(2 * chunk, scales);
        let (sc2, m2) = scale_min_k4(2 * chunk + 1, scales);
        let (u1, u2) = (1u8 << (2 * chunk), 2u8 << (2 * chunk));
        for l in 0..32 {
            let hi1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let hi2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[l] = d * sc1 * f32::from((q[l] & 0xF) + hi1) - dmin * m1;
            y[l + 32] = d * sc2 * f32::from((q[l] >> 4) + hi2) - dmin * m2;
        }
    }
}

/// `ql: [u8; 128], qh: [u8; 64], scales: [i8; 16], d: f16`.
fn q6_k(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 208);
    for half in 0..2 {
        let ql = &b[half * 64..half * 64 + 64];
        let qh = &b[128 + half * 32..128 + half * 32 + 32];
        let sc = &b[192 + half * 8..192 + half * 8 + 8];
        let y = &mut y[half * 128..half * 128 + 128];
        for l in 0..32 {
            let is = l / 16;
            let q = |low: u8, shift: u32| -> f32 {
                f32::from((low | (((qh[l] >> shift) & 3) << 4)) as i8 - 32)
            };
            let s = |k: usize| f32::from(sc[is + k] as i8);
            y[l] = d * s(0) * q(ql[l] & 0xF, 0);
            y[l + 32] = d * s(2) * q(ql[l + 32] & 0xF, 2);
            y[l + 64] = d * s(4) * q(ql[l] >> 4, 4);
            y[l + 96] = d * s(6) * q(ql[l + 32] >> 4, 6);
        }
    }
}

const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn iq4_pairs(dl: f32, qs: &[u8], y: &mut [f32]) {
    for (j, &q) in qs.iter().enumerate() {
        y[j] = dl * f32::from(IQ4_VALUES[usize::from(q & 0xF)]);
        y[j + 16] = dl * f32::from(IQ4_VALUES[usize::from(q >> 4)]);
    }
}

/// `d: f16, qs: [u8; 16]`.
fn iq4_nl(b: &[u8], y: &mut [f32]) {
    iq4_pairs(f16_at(b, 0), &b[2..18], y);
}

/// `d: f16, scales_h: u16, scales_l: [u8; 4], qs: [u8; 128]`.
fn iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let scales_h = u16::from_le_bytes([b[2], b[3]]);
    let scales_l = &b[4..8];
    for ib in 0..8 {
        let lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF;
        let hi = ((scales_h >> (2 * ib)) & 3) as u8;
        let ls = i32::from(lo | (hi << 4)) - 32;
        let qs = &b[8 + ib * 16..8 + ib * 16 + 16];
        iq4_pairs(d * ls as f32, qs, &mut y[ib * 32..ib * 32 + 32]);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    fn fixture(name: &str) -> (Vec<u8>, Vec<f32>) {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("recorded/dequant");
        let blocks = fs::read(dir.join(format!("{name}.blocks"))).unwrap();
        let expected = fs::read(dir.join(format!("{name}.f32")))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (blocks, expected)
    }

    #[test]
    fn matches_llama_cpp_reference() {
        let cases = [
            ("q8_0", GgmlType::Q8_0),
            ("q5_0", GgmlType::Q5_0),
            ("q4_k", GgmlType::Q4K),
            ("q5_k", GgmlType::Q5K),
            ("q6_k", GgmlType::Q6K),
            ("iq4_nl", GgmlType::Iq4Nl),
            ("iq4_xs", GgmlType::Iq4Xs),
            ("iq3_xxs", GgmlType::Iq3Xxs),
            ("iq3_s", GgmlType::Iq3S),
        ];
        for (name, ty) in cases {
            let (blocks, expected) = fixture(name);
            let mut out = vec![0f32; expected.len()];
            dequantize(ty, &blocks, &mut out).unwrap();
            for (i, (got, want)) in out.iter().zip(&expected).enumerate() {
                let tol = want.abs() * 1e-6 + 1e-9;
                assert!((got - want).abs() <= tol, "{name}[{i}]: {got} vs {want}");
            }
        }
    }
}
