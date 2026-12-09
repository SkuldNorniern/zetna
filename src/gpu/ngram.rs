//! Hashed n-gram embedding rows, gathered on the host from the table in
//! the model file.

use super::GpuModelError;
use crate::arch::Ple;
use crate::gguf::{GgmlType, GgufFile};
use crate::model::ModelError;
use crate::quant::{dequantize, supported};

const TABLE: &str = "per_layer_token_embd.weight";

/// Unknown token in a sequence's history, which hashes as a missing one.
pub(super) const UNKNOWN: u32 = u32::MAX;

pub(super) struct HostNgram {
    spec: Ple,
    file: GgufFile,
    rows: u64,
    row_bytes: usize,
    ty: GgmlType,
    raw: Vec<u8>,
}

impl HostNgram {
    /// Reads the table through its own handle so the rows stay on disk.
    pub fn open(g: &GgufFile, spec: &Ple) -> Result<Self, GpuModelError> {
        let missing = || ModelError::Tensor {
            name: TABLE.to_string(),
            expected: vec![spec.dim as u64],
        };
        let t = g.tensor(TABLE).ok_or_else(missing)?;
        let (Some(&width), Some(&rows)) = (t.dims.first(), t.dims.get(1)) else {
            return Err(missing().into());
        };
        if width != spec.dim as u64 || !supported(t.ty) {
            return Err(GpuModelError::Tensor {
                name: TABLE.to_string(),
                ty: t.ty,
            });
        }
        let row_bytes = (t.size / rows.max(1)) as usize;
        Ok(Self {
            spec: spec.clone(),
            file: GgufFile::open(g.path())?,
            rows,
            row_bytes,
            ty: t.ty,
            raw: vec![0; row_bytes],
        })
    }

    /// Appends the f32 rows of every head for each token in `tokens`, fed
    /// at `pos` onward after `history` (the tokens before `pos`, possibly
    /// short or holding `UNKNOWN`), and records the tokens in `history`.
    pub fn gather(
        &mut self,
        history: &mut Vec<u32>,
        pos: usize,
        tokens: &[u32],
        out: &mut Vec<u8>,
    ) -> Result<(), GpuModelError> {
        history.truncate(pos);
        history.resize(pos, UNKNOWN);
        let Some(t) = self.file.tensor(TABLE).cloned() else {
            return Err(ModelError::Tensor {
                name: TABLE.to_string(),
                expected: Vec::new(),
            }
            .into());
        };
        let mut vals = vec![0f32; self.spec.dim];
        let mut window = vec![None; self.spec.ngram];
        for &tok in tokens {
            window[0] = Some(tok);
            for (s, w) in window.iter_mut().enumerate().skip(1) {
                *w = history
                    .len()
                    .checked_sub(s)
                    .map(|i| history[i])
                    .filter(|&x| x != UNKNOWN);
            }
            for row in self.spec.rows(&window) {
                if row >= self.rows {
                    return Err(GpuModelError::Tensor {
                        name: TABLE.to_string(),
                        ty: self.ty,
                    });
                }
                self.file
                    .read_tensor_at(&t, row * self.row_bytes as u64, &mut self.raw)?;
                dequantize(self.ty, &self.raw, &mut vals).map_err(|_| GpuModelError::Tensor {
                    name: TABLE.to_string(),
                    ty: self.ty,
                })?;
                out.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
            }
            history.push(tok);
        }
        Ok(())
    }
}
