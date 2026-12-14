//! How often each expert of a spilled model was routed to, kept between
//! runs in the user's cache directory, so a new load puts the busy experts
//! on the devices from the start. The file is a hint: anything wrong with it
//! means starting without one.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"ZTLY";
const VERSION: u32 = 1;
/// Most layers and experts per layer a file may hold.
const MAX_LAYERS: usize = 1 << 12;
const MAX_EXPERTS: usize = 1 << 16;

/// Score of each expert of each spilled layer, by block index.
pub(super) type Scores = Vec<(u32, Vec<f32>)>;

/// Where the scores of the model at `model` live: named after its file and
/// length, so another model or a changed file does not read them.
pub(super) fn path(model: &Path) -> Option<PathBuf> {
    let base = match env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(env::var_os("HOME")?).join(".cache"),
    };
    let len = fs::metadata(model).ok()?.len();
    let name = model.file_name()?.to_string_lossy();
    Some(base.join("zetna").join(format!("{name}.{len}.tally")))
}

pub(super) fn load(path: &Path) -> Scores {
    fs::read(path)
        .ok()
        .and_then(|raw| parse(&raw))
        .unwrap_or_default()
}

fn parse(raw: &[u8]) -> Option<Scores> {
    let mut at = 0;
    let mut word = || {
        let w = raw.get(at..at + 4)?;
        at += 4;
        Some(u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    };
    if raw.get(..4)? != MAGIC {
        return None;
    }
    word()?;
    if word()? != VERSION {
        return None;
    }
    let layers = word()? as usize;
    if layers > MAX_LAYERS {
        return None;
    }
    let mut out = Vec::with_capacity(layers);
    for _ in 0..layers {
        let block = word()?;
        let n = word()? as usize;
        if n > MAX_EXPERTS {
            return None;
        }
        let scores = (0..n)
            .map(|_| {
                word()
                    .map(f32::from_bits)
                    .filter(|s| s.is_finite() && *s >= 0.0)
            })
            .collect::<Option<Vec<f32>>>()?;
        out.push((block, scores));
    }
    Some(out)
}

/// Writes `scores` over the layers they name, keeping the file's others.
pub(super) fn save(path: &Path, scores: &Scores) {
    let mut all = load(path);
    for (block, s) in scores {
        all.retain(|(b, _)| b != block);
        all.push((*block, s.clone()));
    }
    all.sort_by_key(|(b, _)| *b);
    let mut raw = MAGIC.to_vec();
    raw.extend(VERSION.to_le_bytes());
    raw.extend((all.len() as u32).to_le_bytes());
    for (block, s) in &all {
        raw.extend(block.to_le_bytes());
        raw.extend((s.len() as u32).to_le_bytes());
        raw.extend(s.iter().flat_map(|v| v.to_le_bytes()));
    }
    let Some(dir) = path.parent() else { return };
    let tmp = path.with_extension("tally.tmp");
    let _ = fs::create_dir_all(dir)
        .and_then(|()| fs::write(&tmp, &raw))
        .and_then(|()| fs::rename(&tmp, path));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process;

    #[test]
    fn scores_survive_a_round_trip_and_bad_files_read_as_none() {
        let dir = env::temp_dir().join(format!("zetna-tally-{}", process::id()));
        let path = dir.join("m.gguf.1.tally");
        save(&path, &vec![(3, vec![1.0, 0.5]), (1, vec![2.0])]);
        save(&path, &vec![(3, vec![4.0, 0.0])]);
        assert_eq!(load(&path), vec![(1, vec![2.0]), (3, vec![4.0, 0.0])]);
        let raw = fs::read(&path).unwrap();
        for cut in [0, 4, 12, raw.len() - 1] {
            assert!(parse(&raw[..cut]).is_none());
        }
        let mut huge = raw.clone();
        huge[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse(&huge).is_none());
        let mut nan = raw;
        let last = nan.len() - 4;
        nan[last..].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        assert!(parse(&nan).is_none());
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }
}
