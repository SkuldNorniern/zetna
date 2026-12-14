use std::path::PathBuf;
use std::{error, fmt, io};

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    Truncated {
        offset: u64,
        needed: u64,
    },
    InvalidUtf8 {
        offset: u64,
    },
    UnknownValueType {
        offset: u64,
        id: u32,
    },
    DuplicateKey(String),
    BadAlignment(u64),
    UnknownTensorType {
        tensor: String,
        id: u32,
    },
    BadDimensionCount {
        tensor: String,
        count: u32,
    },
    BadShape {
        tensor: String,
    },
    DuplicateTensor(String),
    MisalignedTensor {
        tensor: String,
        offset: u64,
    },
    TensorOutOfBounds {
        tensor: String,
        end: u64,
        file_len: u64,
    },
    OverlappingTensors {
        first: String,
        second: String,
    },
    BufferSize {
        tensor: String,
        expected: u64,
        got: u64,
    },
    /// A split model's first file not named `*-00001-of-0000N.gguf`.
    SplitName(PathBuf),
    SplitTensors {
        expected: u64,
        found: u64,
    },
    SplitPart {
        tensor: String,
        part: usize,
    },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "gguf: {e}"),
            GgufError::BadMagic(m) => write!(f, "gguf: bad magic {m:?}, not a GGUF file"),
            GgufError::UnsupportedVersion(v) => write!(f, "gguf: unsupported version {v}"),
            GgufError::Truncated { offset, needed } => {
                write!(f, "gguf: file ends at {offset}, {needed} more bytes needed")
            }
            GgufError::InvalidUtf8 { offset } => write!(f, "gguf: string at {offset} is not UTF-8"),
            GgufError::UnknownValueType { offset, id } => {
                write!(f, "gguf: unknown value type {id} at {offset}")
            }
            GgufError::DuplicateKey(k) => write!(f, "gguf: metadata key {k:?} appears twice"),
            GgufError::BadAlignment(a) => write!(f, "gguf: alignment {a} is not a power of two"),
            GgufError::UnknownTensorType { tensor, id } => {
                write!(f, "gguf: tensor {tensor:?} has unknown type {id}")
            }
            GgufError::BadDimensionCount { tensor, count } => {
                write!(f, "gguf: tensor {tensor:?} has {count} dimensions")
            }
            GgufError::BadShape { tensor } => {
                write!(f, "gguf: tensor {tensor:?} shape does not fit its type")
            }
            GgufError::DuplicateTensor(t) => write!(f, "gguf: tensor {t:?} appears twice"),
            GgufError::MisalignedTensor { tensor, offset } => {
                write!(f, "gguf: tensor {tensor:?} data at {offset} is misaligned")
            }
            GgufError::TensorOutOfBounds {
                tensor,
                end,
                file_len,
            } => write!(
                f,
                "gguf: tensor {tensor:?} ends at {end}, past the {file_len}-byte file"
            ),
            GgufError::OverlappingTensors { first, second } => {
                write!(f, "gguf: tensors {first:?} and {second:?} overlap")
            }
            GgufError::BufferSize {
                tensor,
                expected,
                got,
            } => write!(
                f,
                "gguf: tensor {tensor:?} needs a {expected}-byte buffer, got {got}"
            ),
            GgufError::SplitName(p) => write!(
                f,
                "gguf: {} is split but not named *-00001-of-0000N.gguf",
                p.display()
            ),
            GgufError::SplitTensors { expected, found } => write!(
                f,
                "gguf: split model lists {expected} tensors, its files hold {found}"
            ),
            GgufError::SplitPart { tensor, part } => {
                write!(f, "gguf: tensor {tensor:?} is in missing split part {part}")
            }
        }
    }
}

impl error::Error for GgufError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            GgufError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        GgufError::Io(e)
    }
}
