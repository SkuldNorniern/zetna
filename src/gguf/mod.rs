mod error;
mod reader;
mod tensor;
mod value;

use std::collections::HashSet;
#[cfg(test)]
use std::env;
use std::fs::File;
use std::io::BufReader;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub use error::GgufError;
pub use tensor::{GgmlType, TensorInfo};
pub use value::{Array, Value};

use reader::Reader;

const MAGIC: [u8; 4] = *b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_DIMS: u32 = 4;

pub struct GgufFile {
    path: PathBuf,
    files: Vec<File>,
    file_len: u64,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufFile {
    /// Opens a GGUF file. The first file of a split model (`*-00001-of-0000N.gguf`) brings in
    /// the other parts beside it.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let mut g = Self::open_part(path.as_ref())?;
        let count = g.get("split.count").and_then(Value::as_u64).unwrap_or(1);
        if count <= 1 {
            return Ok(g);
        }
        let name = g
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        let stem = name
            .strip_suffix(&format!("-00001-of-{count:05}.gguf"))
            .ok_or_else(|| GgufError::SplitName(g.path.clone()))?
            .to_string();
        let mut names: HashSet<String> = g.tensors.iter().map(|t| t.name.clone()).collect();
        for k in 2..=count {
            let part = g
                .path
                .with_file_name(format!("{stem}-{k:05}-of-{count:05}.gguf"));
            let p = Self::open_part(&part)?;
            let index = g.files.len();
            for mut t in p.tensors {
                if !names.insert(t.name.clone()) {
                    return Err(GgufError::DuplicateTensor(t.name));
                }
                t.part = index;
                g.tensors.push(t);
            }
            g.files.extend(p.files);
            g.file_len += p.file_len;
        }
        let want = g.get("split.tensors.count").and_then(Value::as_u64);
        if want.is_some_and(|w| w != g.tensors.len() as u64) {
            return Err(GgufError::SplitTensors {
                expected: want.unwrap_or(0),
                found: g.tensors.len() as u64,
            });
        }
        Ok(g)
    }

    fn open_part(path: &Path) -> Result<Self, GgufError> {
        let path = path.to_path_buf();
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        let mut r = Reader::new(
            BufReader::with_capacity(1 << 20, file.try_clone()?),
            file_len,
        );

        let magic = r.bytes(4)?;
        if magic != MAGIC {
            let mut m = [0u8; 4];
            m.copy_from_slice(&magic);
            return Err(GgufError::BadMagic(m));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;
        let bound = |n: u64| {
            if n.saturating_mul(24) > file_len {
                Err(GgufError::Truncated {
                    offset: file_len,
                    needed: n.saturating_mul(24),
                })
            } else {
                Ok(n as usize)
            }
        };
        let (tensor_count, kv_count) = (bound(tensor_count)?, bound(kv_count)?);

        let mut metadata = Vec::with_capacity(kv_count);
        let mut keys = HashSet::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.string()?;
            let value = r.value()?;
            if !keys.insert(key.clone()) {
                return Err(GgufError::DuplicateKey(key));
            }
            metadata.push((key, value));
        }

        let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
            Some((_, v)) => {
                let a = v.as_u64().unwrap_or(0);
                if !a.is_power_of_two() {
                    return Err(GgufError::BadAlignment(a));
                }
                a
            }
            None => DEFAULT_ALIGNMENT,
        };

        let mut raw = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let count = r.u32()?;
            if count == 0 || count > MAX_DIMS {
                return Err(GgufError::BadDimensionCount {
                    tensor: name,
                    count,
                });
            }
            let mut dims = Vec::with_capacity(count as usize);
            for _ in 0..count {
                dims.push(r.u64()?);
            }
            let id = r.u32()?;
            let offset = r.u64()?;
            raw.push((name, dims, id, offset));
        }

        let data_offset = r.pos().next_multiple_of(alignment);
        let tensors = validate_tensors(raw, alignment, data_offset, file_len)?;
        Ok(Self {
            path,
            files: vec![file],
            file_len,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(Value::as_str)
    }

    pub fn arch_get(&self, key: &str) -> Option<&Value> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.{key}"))
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn read_tensor(&self, tensor: &TensorInfo, dst: &mut [u8]) -> Result<(), GgufError> {
        if dst.len() as u64 != tensor.size {
            return Err(GgufError::BufferSize {
                tensor: tensor.name.clone(),
                expected: tensor.size,
                got: dst.len() as u64,
            });
        }
        self.part(tensor)?.read_exact_at(dst, tensor.offset)?;
        Ok(())
    }

    /// `dst.len()` bytes of `tensor` starting `at` bytes into its data.
    pub fn read_tensor_at(
        &self,
        tensor: &TensorInfo,
        at: u64,
        dst: &mut [u8],
    ) -> Result<(), GgufError> {
        match at.checked_add(dst.len() as u64) {
            Some(end) if end <= tensor.size => {}
            _ => {
                return Err(GgufError::BufferSize {
                    tensor: tensor.name.clone(),
                    expected: tensor.size,
                    got: at.saturating_add(dst.len() as u64),
                });
            }
        }
        self.part(tensor)?.read_exact_at(dst, tensor.offset + at)?;
        Ok(())
    }

    fn part(&self, tensor: &TensorInfo) -> Result<&File, GgufError> {
        self.files
            .get(tensor.part)
            .ok_or_else(|| GgufError::SplitPart {
                tensor: tensor.name.clone(),
                part: tensor.part,
            })
    }

    /// Total bytes over every file of the model.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }
}

/// Root of the test models, `$ZETNA_MODELS` or `~/.lmstudio/models`.
#[cfg(test)]
pub(crate) fn test_models() -> Option<PathBuf> {
    env::var_os("ZETNA_MODELS")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| Path::new(&h).join(".lmstudio/models")))
}

/// A test model under `test_models()`, or `None` to skip; with
/// `ZETNA_REQUIRE_MODELS` set a missing one fails the test instead.
#[cfg(test)]
pub(crate) fn test_model(rel: &str) -> Option<PathBuf> {
    let path = test_models().map(|r| r.join(rel)).filter(|p| p.exists());
    if path.is_none() && env::var_os("ZETNA_REQUIRE_MODELS").is_some() {
        panic!("ZETNA_REQUIRE_MODELS: no model {rel}");
    }
    path
}

fn validate_tensors(
    raw: Vec<(String, Vec<u64>, u32, u64)>,
    alignment: u64,
    data_offset: u64,
    file_len: u64,
) -> Result<Vec<TensorInfo>, GgufError> {
    let mut names = HashSet::with_capacity(raw.len());
    let mut tensors = Vec::with_capacity(raw.len());
    for (name, dims, id, rel) in raw {
        let Some(ty) = GgmlType::from_id(id) else {
            return Err(GgufError::UnknownTensorType { tensor: name, id });
        };
        let Some(size) = tensor::data_size(&dims, ty) else {
            return Err(GgufError::BadShape { tensor: name });
        };
        if rel % alignment != 0 {
            return Err(GgufError::MisalignedTensor {
                tensor: name,
                offset: rel,
            });
        }
        let end = data_offset
            .checked_add(rel)
            .and_then(|o| o.checked_add(size));
        match end {
            Some(end) if end <= file_len => {}
            end => {
                return Err(GgufError::TensorOutOfBounds {
                    tensor: name,
                    end: end.unwrap_or(u64::MAX),
                    file_len,
                });
            }
        }
        if !names.insert(name.clone()) {
            return Err(GgufError::DuplicateTensor(name));
        }
        tensors.push(TensorInfo {
            name,
            dims,
            ty,
            offset: data_offset + rel,
            size,
            part: 0,
        });
    }

    let mut order: Vec<&TensorInfo> = tensors.iter().filter(|t| t.size > 0).collect();
    order.sort_by_key(|t| t.offset);
    for pair in order.windows(2) {
        if pair[0].offset + pair[0].size > pair[1].offset {
            return Err(GgufError::OverlappingTensors {
                first: pair[0].name.clone(),
                second: pair[1].name.clone(),
            });
        }
    }
    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::{env, fs, process};

    use super::*;

    #[derive(Default)]
    struct Builder {
        kv: Vec<u8>,
        kv_count: u64,
        tensors: Vec<u8>,
        tensor_count: u64,
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    impl Builder {
        fn key(&mut self, key: &str, id: u32, payload: &[u8]) -> &mut Self {
            put_str(&mut self.kv, key);
            self.kv.extend(id.to_le_bytes());
            self.kv.extend(payload);
            self.kv_count += 1;
            self
        }

        fn str_key(&mut self, key: &str, value: &str) -> &mut Self {
            let mut p = Vec::new();
            put_str(&mut p, value);
            self.key(key, 8, &p)
        }

        fn u32_key(&mut self, key: &str, value: u32) -> &mut Self {
            self.key(key, 4, &value.to_le_bytes())
        }

        fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, offset: u64) -> &mut Self {
            put_str(&mut self.tensors, name);
            self.tensors.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                self.tensors.extend(d.to_le_bytes());
            }
            self.tensors.extend(ty.to_le_bytes());
            self.tensors.extend(offset.to_le_bytes());
            self.tensor_count += 1;
            self
        }

        fn build(&self, alignment: usize, data: &[u8]) -> Vec<u8> {
            let mut out = b"GGUF".to_vec();
            out.extend(3u32.to_le_bytes());
            out.extend(self.tensor_count.to_le_bytes());
            out.extend(self.kv_count.to_le_bytes());
            out.extend(&self.kv);
            out.extend(&self.tensors);
            out.resize(out.len().next_multiple_of(alignment), 0);
            out.extend(data);
            out
        }
    }

    struct TempFile(PathBuf);

    impl TempFile {
        fn at(path: PathBuf, bytes: &[u8]) -> Self {
            fs::write(&path, bytes).unwrap();
            Self(path)
        }

        fn new(bytes: &[u8]) -> Self {
            static N: AtomicU32 = AtomicU32::new(0);
            let path = env::temp_dir().join(format!(
                "zetna-gguf-{}-{}.gguf",
                process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn open(bytes: &[u8]) -> Result<GgufFile, GgufError> {
        let file = TempFile::new(bytes);
        GgufFile::open(&file.0)
    }

    #[test]
    fn reads_metadata_tensors_and_data() {
        let mut b = Builder::default();
        b.str_key("general.architecture", "qwen35")
            .u32_key("qwen35.block_count", 65);
        let mut arr = 4u32.to_le_bytes().to_vec();
        arr.extend(3u64.to_le_bytes());
        for v in [11u32, 11, 10] {
            arr.extend(v.to_le_bytes());
        }
        b.key("qwen35.rope.dimension_sections", 9, &arr);
        b.tensor("norm", &[8], 0, 0).tensor("w", &[32, 1], 8, 32);
        let mut data = vec![0u8; 32 + 34];
        for i in 0..8 {
            data[i * 4..i * 4 + 4].copy_from_slice(&(i as f32).to_le_bytes());
        }
        data[32] = 0xAB;
        let g = open(&b.build(32, &data)).unwrap();

        assert_eq!(g.version, 3);
        assert_eq!(g.architecture(), Some("qwen35"));
        assert_eq!(g.arch_get("block_count").and_then(Value::as_u64), Some(65));
        assert_eq!(
            g.arch_get("rope.dimension_sections"),
            Some(&Value::Array(Array::U32(vec![11, 11, 10])))
        );
        assert_eq!(g.tensors.len(), 2);
        let w = g.tensor("w").unwrap();
        assert_eq!((w.ty, w.size, w.elements()), (GgmlType::Q8_0, 34, 32));
        assert_eq!(w.offset, g.data_offset + 32);

        let norm = g.tensor("norm").unwrap();
        let mut buf = vec![0u8; norm.size as usize];
        g.read_tensor(norm, &mut buf).unwrap();
        assert_eq!(f32::from_le_bytes(buf[12..16].try_into().unwrap()), 3.0);
        let mut wb = vec![0u8; 34];
        g.read_tensor(w, &mut wb).unwrap();
        assert_eq!(wb[0], 0xAB);
        assert!(matches!(
            g.read_tensor(w, &mut buf),
            Err(GgufError::BufferSize { .. })
        ));
    }

    #[test]
    fn opens_split_model_from_first_part() {
        let stem = env::temp_dir().join(format!("zetna-split-{}", process::id()));
        let name = |k: u32| PathBuf::from(format!("{}-{k:05}-of-00002.gguf", stem.display()));
        let mut first = Builder::default();
        first
            .str_key("general.architecture", "qwen35")
            .u32_key("split.count", 2)
            .u32_key("split.tensors.count", 2)
            .tensor("a", &[8], 0, 0);
        let mut second = Builder::default();
        second.u32_key("split.count", 2).tensor("b", &[8], 0, 0);
        let data = |v: f32| (0..8).flat_map(|_| v.to_le_bytes()).collect::<Vec<u8>>();
        let parts = [
            TempFile::at(name(1), &first.build(32, &data(1.0))),
            TempFile::at(name(2), &second.build(32, &data(2.0))),
        ];
        let g = GgufFile::open(&parts[0].0).unwrap();
        let mut buf = vec![0u8; 32];
        g.read_tensor(g.tensor("b").unwrap(), &mut buf).unwrap();
        assert_eq!(f32::from_le_bytes(buf[..4].try_into().unwrap()), 2.0);
        g.read_tensor(g.tensor("a").unwrap(), &mut buf).unwrap();
        assert_eq!(f32::from_le_bytes(buf[..4].try_into().unwrap()), 1.0);
        drop(parts);
    }

    #[test]
    fn rejects_truncation_and_huge_counts_without_allocating() {
        let mut b = Builder::default();
        b.str_key("general.architecture", "qwen35");
        let bytes = b.build(32, &[]);
        assert!(matches!(
            open(&bytes[..30]),
            Err(GgufError::Truncated { .. })
        ));

        let mut arr = 8u32.to_le_bytes().to_vec();
        arr.extend((1u64 << 60).to_le_bytes());
        let mut b = Builder::default();
        b.key("tokenizer.ggml.tokens", 9, &arr);
        assert!(matches!(
            open(&b.build(32, &[])),
            Err(GgufError::Truncated { .. })
        ));

        let mut p = (1u64 << 40).to_le_bytes().to_vec();
        p.extend(b"abc");
        let mut b = Builder::default();
        b.key("general.name", 8, &p);
        assert!(matches!(
            open(&b.build(32, &[])),
            Err(GgufError::Truncated { .. })
        ));
    }

    #[test]
    fn reads_local_lmstudio_models() {
        let Some(root) = test_models() else {
            return;
        };
        let Ok(orgs) = fs::read_dir(&root) else {
            return;
        };
        let mut checked = 0;
        for org in orgs.flatten() {
            for model in fs::read_dir(org.path()).into_iter().flatten().flatten() {
                for file in fs::read_dir(model.path()).into_iter().flatten().flatten() {
                    let path = file.path();
                    let big = file.metadata().is_ok_and(|m| m.len() > 1 << 30);
                    let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
                    let later_part =
                        name.is_some_and(|n| n.contains("-of-") && !n.contains("-00001-of-"));
                    if path.extension().is_some_and(|e| e == "gguf") && big && !later_part {
                        let g = GgufFile::open(&path)
                            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                        assert!(g.architecture().is_some(), "{}", path.display());
                        let data: u64 = g.tensors.iter().map(|t| t.size).sum();
                        assert!(data <= g.file_len() - g.data_offset, "{}", path.display());
                        checked += 1;
                    }
                }
            }
        }
        eprintln!("checked {checked} local GGUF files");
    }
}
