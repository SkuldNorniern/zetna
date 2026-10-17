use std::io::Read;

use super::GgufError;
use super::value::{Array, Value};

pub(super) struct Reader<R> {
    inner: R,
    pos: u64,
    len: u64,
}

impl<R: Read> Reader<R> {
    pub(super) fn new(inner: R, len: u64) -> Self {
        Self { inner, pos: 0, len }
    }

    pub(super) fn pos(&self) -> u64 {
        self.pos
    }

    fn need(&self, n: u64) -> Result<(), GgufError> {
        if self.len.saturating_sub(self.pos) < n {
            return Err(GgufError::Truncated {
                offset: self.len,
                needed: n - self.len.saturating_sub(self.pos),
            });
        }
        Ok(())
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        self.need(N as u64)?;
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf)?;
        self.pos += N as u64;
        Ok(buf)
    }

    pub(super) fn bytes(&mut self, n: u64) -> Result<Vec<u8>, GgufError> {
        self.need(n)?;
        let mut buf = vec![0u8; n as usize];
        self.inner.read_exact(&mut buf)?;
        self.pos += n;
        Ok(buf)
    }

    pub(super) fn u32(&mut self) -> Result<u32, GgufError> {
        self.array().map(u32::from_le_bytes)
    }

    pub(super) fn u64(&mut self) -> Result<u64, GgufError> {
        self.array().map(u64::from_le_bytes)
    }

    pub(super) fn string(&mut self) -> Result<String, GgufError> {
        let len = self.u64()?;
        let offset = self.pos;
        let bytes = self.bytes(len)?;
        String::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8 { offset })
    }

    fn count(&mut self, min_size: u64) -> Result<usize, GgufError> {
        let n = self.u64()?;
        self.need(n.saturating_mul(min_size))?;
        usize::try_from(n).map_err(|_| GgufError::Truncated {
            offset: self.len,
            needed: n,
        })
    }

    pub(super) fn value(&mut self) -> Result<Value, GgufError> {
        let offset = self.pos;
        let id = self.u32()?;
        self.value_of(id, offset)
    }

    fn value_of(&mut self, id: u32, offset: u64) -> Result<Value, GgufError> {
        Ok(match id {
            0 => Value::U8(u8::from_le_bytes(self.array()?)),
            1 => Value::I8(i8::from_le_bytes(self.array()?)),
            2 => Value::U16(u16::from_le_bytes(self.array()?)),
            3 => Value::I16(i16::from_le_bytes(self.array()?)),
            4 => Value::U32(u32::from_le_bytes(self.array()?)),
            5 => Value::I32(i32::from_le_bytes(self.array()?)),
            6 => Value::F32(f32::from_le_bytes(self.array()?)),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => Value::Array(self.array_value()?),
            10 => Value::U64(u64::from_le_bytes(self.array()?)),
            11 => Value::I64(i64::from_le_bytes(self.array()?)),
            12 => Value::F64(f64::from_le_bytes(self.array()?)),
            id => return Err(GgufError::UnknownValueType { offset, id }),
        })
    }

    fn array_value(&mut self) -> Result<Array, GgufError> {
        let offset = self.pos;
        let id = self.u32()?;
        Ok(match id {
            0 => Array::U8(self.elements(1, |r| r.array().map(u8::from_le_bytes))?),
            1 => Array::I8(self.elements(1, |r| r.array().map(i8::from_le_bytes))?),
            2 => Array::U16(self.elements(2, |r| r.array().map(u16::from_le_bytes))?),
            3 => Array::I16(self.elements(2, |r| r.array().map(i16::from_le_bytes))?),
            4 => Array::U32(self.elements(4, |r| r.array().map(u32::from_le_bytes))?),
            5 => Array::I32(self.elements(4, |r| r.array().map(i32::from_le_bytes))?),
            6 => Array::F32(self.elements(4, |r| r.array().map(f32::from_le_bytes))?),
            7 => Array::Bool(self.elements(1, |r| r.array::<1>().map(|b| b[0] != 0))?),
            8 => Array::Str(self.elements(8, Self::string)?),
            9 => Array::Nested(self.elements(12, Self::array_value)?),
            10 => Array::U64(self.elements(8, |r| r.array().map(u64::from_le_bytes))?),
            11 => Array::I64(self.elements(8, |r| r.array().map(i64::from_le_bytes))?),
            12 => Array::F64(self.elements(8, |r| r.array().map(f64::from_le_bytes))?),
            id => return Err(GgufError::UnknownValueType { offset, id }),
        })
    }

    fn elements<T>(
        &mut self,
        min_size: u64,
        mut one: impl FnMut(&mut Self) -> Result<T, GgufError>,
    ) -> Result<Vec<T>, GgufError> {
        let n = self.count(min_size)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(one(self)?);
        }
        Ok(out)
    }
}
