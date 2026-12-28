//! Reads how large a model is from the start of its file.

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelSize {
    pub params: u64,
    /// Mixture of experts: only a part of the model is used for each token
    pub moe: bool,
}

const STRING: u32 = 8;
const ARRAY: u32 = 9;

struct Reader(BufReader<File>);

impl Reader {
    fn u32(&mut self) -> Result<u32> {
        let mut bytes = [0; 4];
        self.0.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64> {
        let mut bytes = [0; 8];
        self.0.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn string(&mut self) -> Result<String> {
        let length = self.u64()?;
        // Only for names. A damaged file must not make this reserve gigabytes.
        if length > 65_536 {
            bail!("name is too long");
        }
        let mut bytes = vec![0; length as usize];
        self.0.read_exact(&mut bytes)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn skip(&mut self, bytes: u64) -> Result<()> {
        self.0.seek_relative(i64::try_from(bytes)?)?;
        Ok(())
    }

    fn skip_value(&mut self, kind: u32) -> Result<()> {
        match kind {
            STRING => {
                let length = self.u64()?;
                self.skip(length)
            }
            ARRAY => {
                let (kind, count) = (self.u32()?, self.u64()?);
                if kind == STRING || kind == ARRAY {
                    (0..count).try_for_each(|_| self.skip_value(kind))
                } else {
                    self.skip(count.checked_mul(width(kind)?).context("array is too long")?)
                }
            }
            _ => self.skip(width(kind)?),
        }
    }
}

fn width(kind: u32) -> Result<u64> {
    Ok(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => bail!("unknown value type {kind}"),
    })
}

fn read_file(path: &Path) -> Result<ModelSize> {
    let mut file = Reader(BufReader::new(File::open(path)?));
    let mut magic = [0; 4];
    file.0.read_exact(&mut magic)?;
    if &magic != b"GGUF" || !(2..=3).contains(&file.u32()?) {
        bail!("not a supported GGUF file");
    }
    let (tensors, values) = (file.u64()?, file.u64()?);
    let mut moe = false;
    for _ in 0..values {
        let key = file.string()?;
        let kind = file.u32()?;
        if key.ends_with(".expert_count") && kind == 4 {
            moe = file.u32()? > 1;
        } else {
            file.skip_value(kind)?;
        }
    }
    let mut params: u64 = 0;
    for _ in 0..tensors {
        file.string()?;
        let mut size: u64 = 1;
        for _ in 0..file.u32()? {
            size = size.checked_mul(file.u64()?).context("tensor is too large")?;
        }
        params = params.checked_add(size).context("model is too large")?;
        (file.u32()?, file.u64()?); // its type and position
    }
    Ok(ModelSize { params, moe })
}

/// Large models can be split into files that end with "-00001-of-00003.gguf".
pub fn parts(path: &Path) -> Vec<PathBuf> {
    let split = || {
        let stem = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
        let (start, count) = stem.rsplit_once("-of-")?;
        let name = start.strip_suffix("-00001")?;
        let total: u32 = count.parse().ok().filter(|n| count.len() == 5 && *n > 0)?;
        Some((1..=total).map(|i| path.with_file_name(format!("{name}-{i:05}-of-{count}.gguf"))).collect())
    };
    split().unwrap_or_else(|| vec![path.to_path_buf()])
}

pub fn model_size(path: &Path) -> Result<ModelSize> {
    let mut size = ModelSize { params: 0, moe: false };
    for part in parts(path) {
        let read = read_file(&part).with_context(|| format!("Could not read the size of {}", part.display()))?;
        size.params = size.params.saturating_add(read.params);
        size.moe |= read.moe;
    }
    Ok(size)
}
