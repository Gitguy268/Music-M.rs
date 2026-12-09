//! Read-only access to tensors in one or more safetensors files.

#[cfg(not(target_arch = "wasm32"))]
use anyhow::Context;
use anyhow::{Result, anyhow, bail};
use std::borrow::Cow;
use std::collections::HashMap;

/// Element type of a stored tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
    U32,
}

impl DType {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "I32" => Self::I32,
            "U32" => Self::U32,
            other => bail!("unsupported dtype {other}"),
        })
    }

    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }
}

/// One tensor: where its bytes are and what they hold.
#[derive(Clone, Debug)]
pub struct Entry {
    pub dtype: DType,
    pub shape: Vec<usize>,
    file: usize,
    start: usize,
    end: usize,
}

impl Entry {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Bytes of a file: memory-mapped natively, owned in the browser.
pub enum Blob {
    Owned(Vec<u8>),
    #[cfg(not(target_arch = "wasm32"))]
    Mapped(memmap2::Mmap),
}

impl std::ops::Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Blob::Owned(v) => v,
            #[cfg(not(target_arch = "wasm32"))]
            Blob::Mapped(m) => m,
        }
    }
}

/// Tensors from several safetensors files, looked up by name.
#[derive(Default)]
pub struct Store {
    files: Vec<Blob>,
    entries: HashMap<String, Entry>,
    /// Metadata of every file, merged.
    pub metadata: HashMap<String, String>,
}

impl Store {
    pub fn new() -> Self {
        Self::default()
    }

    /// Memory-maps a safetensors file and adds its tensors. `prefix` is put
    /// in front of every name.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn add_file(&mut self, path: &std::path::Path, prefix: &str) -> Result<()> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: model files are not changed while they are in use.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        self.add_blob(Blob::Mapped(map), prefix)
            .with_context(|| format!("read {}", path.display()))
    }

    /// Adds the tensors of a safetensors file held in memory.
    pub fn add_blob(&mut self, blob: Blob, prefix: &str) -> Result<()> {
        let index = self.files.len();
        let (header_len, meta) = safetensors::SafeTensors::read_metadata(&blob)?;
        let base = 8 + header_len;
        if let Some(m) = meta.metadata() {
            self.metadata
                .extend(m.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        for (name, info) in meta.tensors() {
            let dtype = DType::parse(&format!("{:?}", info.dtype))?;
            let (s, e) = info.data_offsets;
            self.entries.insert(
                format!("{prefix}{name}"),
                Entry {
                    dtype,
                    shape: info.shape.clone(),
                    file: index,
                    start: base + s,
                    end: base + e,
                },
            );
        }
        self.files.push(blob);
        Ok(())
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name}"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self.entry(name)?;
        Ok(&self.files[e.file][e.start..e.end])
    }

    /// The tensor as f32 values: borrowed when stored as aligned f32, else converted.
    pub fn f32(&self, name: &str) -> Result<Cow<'_, [f32]>> {
        let e = self.entry(name)?;
        let b = self.bytes(name)?;
        Ok(match e.dtype {
            DType::F32 => match bytemuck::try_cast_slice::<u8, f32>(b) {
                Ok(s) => Cow::Borrowed(s),
                Err(_) => Cow::Owned(
                    b.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                ),
            },
            DType::F16 => Cow::Owned(
                b.chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
            ),
            DType::BF16 => Cow::Owned(
                b.chunks_exact(2)
                    .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
            ),
            other => bail!("{name}: expected a float tensor, got {other:?}"),
        })
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.entry(name)?.shape)
    }
}
