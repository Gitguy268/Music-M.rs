//! Converts Google's f32 checkpoint into Music-M.rs weights: every matrix
//! stored `[out][in]` as f16, q8 or q4 (blocks of 32 with one f16 scale), the
//! layout the GPU kernels read. See `docs/FORMAT.md`.

use crate::config::{self, DEPTH, Dims, ENCODER, TEMPORAL};
use crate::store::Store;
use anyhow::{Context, Result, bail, ensure};
use half::f16;
use rayon::prelude::*;
use safetensors::Dtype;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    F16,
    Q8,
    Q4,
}

impl Format {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "f16" => Format::F16,
            "q8" | "int8" => Format::Q8,
            "q4" | "4bit" => Format::Q4,
            _ => bail!("unknown format {s} (f16, q8, q4)"),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Format::F16 => "f16",
            Format::Q8 => "q8",
            Format::Q4 => "q4",
        }
    }
}

/// Chooses a format per matrix: a default plus `prefix=format` overrides
/// (the longest matching prefix wins), e.g. `q4,dep=q8,embed=q8`.
#[derive(Clone, Debug)]
pub struct Recipe {
    pub spec: String,
    default: Format,
    overrides: Vec<(String, Format)>,
    /// Per-matrix input importance (mean squared input per column), from calibration.
    pub importance: Option<std::sync::Arc<HashMap<String, Vec<f32>>>>,
}

impl Recipe {
    pub fn parse(spec: &str) -> Result<Self> {
        let mut parts = spec.split(',');
        let default = Format::parse(parts.next().unwrap_or("f16").trim())?;
        let mut overrides = Vec::new();
        for p in parts {
            let (k, v) = p
                .split_once('=')
                .with_context(|| format!("bad recipe part {p}"))?;
            overrides.push((k.trim().to_string(), Format::parse(v.trim())?));
        }
        Ok(Self {
            spec: spec.into(),
            default,
            overrides,
            importance: None,
        })
    }

    pub fn single(f: Format) -> Self {
        Self {
            spec: f.name().into(),
            default: f,
            overrides: Vec::new(),
            importance: None,
        }
    }

    pub fn format_for(&self, name: &str) -> Format {
        self.overrides
            .iter()
            .filter(|(p, _)| name.starts_with(p.as_str()))
            .max_by_key(|(p, _)| p.len())
            .map_or(self.default, |(_, f)| *f)
    }
}

/// One output tensor.
pub struct Out {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl safetensors::View for &Out {
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn f32s(name: &str, shape: Vec<usize>, v: &[f32]) -> Out {
    Out {
        name: name.into(),
        dtype: Dtype::F32,
        shape,
        data: bytemuck::cast_slice(v).to_vec(),
    }
}

fn f16s(name: &str, shape: Vec<usize>, v: &[f32]) -> Out {
    let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
    Out {
        name: name.into(),
        dtype: Dtype::F16,
        shape,
        data: bytemuck::cast_slice(&h).to_vec(),
    }
}

/// Quantizes one block of 32 to q8: `w ≈ (q / 127) * s`.
pub fn q8_block(w: &[f32]) -> (f16, [i8; BLOCK]) {
    let amax = w.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let s = f16::from_f32(amax);
    let mut q = [0i8; BLOCK];
    if s.to_f32() > 0.0 {
        let inv = 127.0 / s.to_f32();
        for (o, &x) in q.iter_mut().zip(w) {
            *o = (x * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (s, q)
}

/// Quantizes one block of 32 to q4: `w ≈ (n - 8) * s`, `n` in 0..16.
/// Searches scales around `max / -8` and `max / 7`, refits each candidate's
/// scale by least squares (weighted by `imp`, per-column importance, when
/// given) and keeps the one with the least weighted squared error.
pub fn q4_block_weighted(w: &[f32], imp: Option<&[f32]>) -> (f16, [u8; BLOCK]) {
    let m = w
        .iter()
        .fold(0.0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
    let mut best = (f32::INFINITY, f16::ZERO, [8u8; BLOCK]);
    if m == 0.0 {
        return (f16::ZERO, best.2);
    }
    let weight = |i: usize| imp.map_or(1.0, |v| v[i]);
    let eval = |sf: f32, best: &mut (f32, f16, [u8; BLOCK])| {
        if sf == 0.0 || !sf.is_finite() {
            return;
        }
        // Quantize with sf, refit the scale, quantize again with the stored f16 scale.
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (i, &x) in w.iter().enumerate() {
            let q = (x / sf).round().clamp(-8.0, 7.0);
            num += weight(i) * x * q;
            den += weight(i) * q * q;
        }
        let refit = if den > 0.0 { num / den } else { sf };
        for cand in [sf, refit] {
            let s = f16::from_f32(cand);
            let sv = s.to_f32();
            if sv == 0.0 {
                continue;
            }
            let mut n = [0u8; BLOCK];
            let mut err = 0.0f32;
            for (i, (o, &x)) in n.iter_mut().zip(w).enumerate() {
                let q = (x / sv).round().clamp(-8.0, 7.0);
                *o = (q + 8.0) as u8;
                let d = x - q * sv;
                err += weight(i) * d * d;
            }
            if err < best.0 {
                *best = (err, s, n);
            }
        }
    };
    for i in 0..=24 {
        eval(m / (-8.0 + 0.0625 * i as f32), &mut best);
        eval(m / (7.0 + 0.0625 * i as f32), &mut best);
    }
    (best.1, best.2)
}

pub fn q4_block(w: &[f32]) -> (f16, [u8; BLOCK]) {
    q4_block_weighted(w, None)
}

/// Packs 32 nibbles into 16 bytes: word k holds elements 8k..8k+3 in its low
/// nibbles and 8k+4..8k+7 in its high nibbles.
pub fn pack_q4(n: &[u8; BLOCK]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for k in 0..4 {
        for j in 0..4 {
            out[4 * k + j] = n[8 * k + j] | (n[8 * k + 4 + j] << 4);
        }
    }
    out
}

/// Stores a `[rows][cols]` matrix in the chosen format.
pub fn matrix(name: &str, rows: usize, cols: usize, w: &[f32], recipe: &Recipe) -> Vec<Out> {
    let fmt = recipe.format_for(name);
    assert_eq!(w.len(), rows * cols, "{name}");
    assert_eq!(cols % BLOCK, 0, "{name}: {cols} columns");
    match fmt {
        Format::F16 => vec![f16s(name, vec![rows, cols], w)],
        Format::Q8 => {
            let blocks: Vec<(f16, [i8; BLOCK])> = w.par_chunks(BLOCK).map(q8_block).collect();
            let q: Vec<u8> = blocks
                .iter()
                .flat_map(|(_, q)| q.iter().map(|&v| v as u8))
                .collect();
            let s: Vec<f16> = blocks.iter().map(|(s, _)| *s).collect();
            vec![
                Out {
                    name: format!("{name}.q8"),
                    dtype: Dtype::I8,
                    shape: vec![rows, cols],
                    data: q,
                },
                Out {
                    name: format!("{name}.s"),
                    dtype: Dtype::F16,
                    shape: vec![rows, cols / BLOCK],
                    data: bytemuck::cast_slice(&s).to_vec(),
                },
            ]
        }
        Format::Q4 => {
            let imp = recipe
                .importance
                .as_ref()
                .and_then(|m| m.get(name))
                .filter(|v| v.len() == cols);
            let nb = cols / BLOCK;
            let blocks: Vec<(f16, [u8; BLOCK])> = w
                .par_chunks(BLOCK)
                .enumerate()
                .map(|(i, b)| {
                    q4_block_weighted(b, imp.map(|v| &v[(i % nb) * BLOCK..(i % nb + 1) * BLOCK]))
                })
                .collect();
            let q: Vec<u8> = blocks.iter().flat_map(|(_, n)| pack_q4(n)).collect();
            let s: Vec<f16> = blocks.iter().map(|(s, _)| *s).collect();
            vec![
                Out {
                    name: format!("{name}.q4"),
                    dtype: Dtype::U8,
                    shape: vec![rows, cols / 2],
                    data: q,
                },
                Out {
                    name: format!("{name}.s"),
                    dtype: Dtype::F16,
                    shape: vec![rows, cols / BLOCK],
                    data: bytemuck::cast_slice(&s).to_vec(),
                },
            ]
        }
    }
}

/// `[in][out]` → `[out][in]`.
fn transpose(w: &[f32], inp: usize, out: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; w.len()];
    t.par_chunks_mut(inp).enumerate().for_each(|(o, row)| {
        for (i, v) in row.iter_mut().enumerate() {
            *v = w[i * out + o];
        }
    });
    t
}

struct Src<'a> {
    s: &'a Store,
    prefix: String,
}

impl Src<'_> {
    fn get(&self, name: &str) -> Result<Cow<'_, [f32]>> {
        self.s
            .f32(&format!("{}{name}", self.prefix))
            .with_context(|| format!("missing {name}"))
    }
}

fn attention(
    src: &Src,
    p: &str,
    out: &str,
    d: Dims,
    sinks: bool,
    cross: bool,
    fmt: &Recipe,
    emit: &mut dyn FnMut(Out) -> Result<()>,
) -> Result<()> {
    let width = d.heads * d.head_dim;
    emit(f32s(
        &format!("{out}.pre"),
        vec![d.model],
        &src.get(&format!("{p}pre_norm/scale"))?,
    ))?;
    emit(f32s(
        &format!("{out}.post"),
        vec![d.model],
        &src.get(&format!("{p}post_norm/scale"))?,
    ))?;
    let q = transpose(
        &src.get(&format!("{p}attention/query_projection/kernel"))?,
        d.model,
        width,
    );
    let k = transpose(
        &src.get(&format!("{p}attention/key_projection/kernel"))?,
        d.model,
        width,
    );
    let v = transpose(
        &src.get(&format!("{p}attention/value_projection/kernel"))?,
        d.model,
        width,
    );
    let mats = if cross {
        let mut kv = k;
        kv.extend_from_slice(&v);
        let mut m = matrix(&format!("{out}.q"), width, d.model, &q, fmt);
        m.extend(matrix(&format!("{out}.kv"), 2 * width, d.model, &kv, fmt));
        m
    } else {
        let mut qkv = q;
        qkv.extend_from_slice(&k);
        qkv.extend_from_slice(&v);
        matrix(&format!("{out}.qkv"), 3 * width, d.model, &qkv, fmt)
    };
    for m in mats {
        emit(m)?;
    }
    // The output projection kernel is already [out][in].
    for m in matrix(
        &format!("{out}.o"),
        d.model,
        width,
        &src.get(&format!("{p}output_projection/kernel"))?,
        fmt,
    ) {
        emit(m)?;
    }
    if sinks {
        emit(f32s(
            &format!("{out}.sink"),
            vec![d.heads],
            &src.get(&format!("{p}attention/sink_scalars"))?,
        ))?;
    }
    Ok(())
}

fn ffn(
    src: &Src,
    p: &str,
    out: &str,
    d: Dims,
    fmt: &Recipe,
    emit: &mut dyn FnMut(Out) -> Result<()>,
) -> Result<()> {
    emit(f32s(
        &format!("{out}.pre"),
        vec![d.model],
        &src.get(&format!("{p}pre_norm/scale"))?,
    ))?;
    emit(f32s(
        &format!("{out}.post"),
        vec![d.model],
        &src.get(&format!("{p}post_norm/scale"))?,
    ))?;
    let w1 = transpose(
        &src.get(&format!("{p}ffn_layer1/kernel"))?,
        d.model,
        d.hidden,
    );
    let w2 = transpose(
        &src.get(&format!("{p}ffn_layer2/kernel"))?,
        d.hidden,
        d.model,
    );
    for m in matrix(&format!("{out}.w1"), d.hidden, d.model, &w1, fmt)
        .into_iter()
        .chain(matrix(&format!("{out}.w2"), d.model, d.hidden, &w2, fmt))
    {
        emit(m)?;
    }
    emit(f32s(
        &format!("{out}.b1"),
        vec![d.hidden],
        &src.get(&format!("{p}ffn_layer1/bias"))?,
    ))?;
    emit(f32s(
        &format!("{out}.b2"),
        vec![d.model],
        &src.get(&format!("{p}ffn_layer2/bias"))?,
    ))?;
    Ok(())
}

fn stack(
    src: &Src,
    p: &str,
    out: &str,
    d: Dims,
    sinks: bool,
    cross: bool,
    fmt: &Recipe,
    emit: &mut dyn FnMut(Out) -> Result<()>,
) -> Result<()> {
    for i in 0..d.layers {
        let lp = format!("{p}x_layers_{i}/");
        let lo = format!("{out}.{i}");
        attention(
            src,
            &format!("{lp}self_attention/"),
            &format!("{lo}.sa"),
            d,
            sinks,
            false,
            fmt,
            emit,
        )?;
        if cross {
            attention(
                src,
                &format!("{lp}cross_attention/"),
                &format!("{lo}.ca"),
                d,
                sinks,
                true,
                fmt,
                emit,
            )?;
        }
        ffn(src, &format!("{lp}ffn/"), &format!("{lo}.ff"), d, fmt, emit)?;
    }
    Ok(())
}

/// Emits every transformer tensor of the Music-M.rs format.
pub fn convert_llm(
    s: &Store,
    prefix: &str,
    fmt: &Recipe,
    emit: &mut dyn FnMut(Out) -> Result<()>,
) -> Result<()> {
    let src = Src {
        s,
        prefix: prefix.into(),
    };
    let e = "encoder/body/";
    let d = "decoder/";
    // Conditioning tables stay f16 in every format (gathered on the CPU).
    let style = src.get(&format!(
        "{e}layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding"
    ))?;
    emit(f16s(
        "cond.style",
        vec![style.len() / config::STYLE_EMBED, config::STYLE_EMBED],
        &style,
    ))?;
    let dense = transpose(
        &src.get(&format!(
            "{e}layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel"
        ))?,
        config::STYLE_EMBED,
        ENCODER.model,
    );
    emit(f16s(
        "cond.style_dense",
        vec![ENCODER.model, config::STYLE_EMBED],
        &dense,
    ))?;
    let regular = src.get(&format!(
        "{e}layers_1/branched_regular_embedder/regular_embedder/embedding"
    ))?;
    emit(f16s(
        "cond.regular",
        vec![regular.len() / ENCODER.model, ENCODER.model],
        &regular,
    ))?;

    stack(
        &src,
        &format!("{e}transformer/"),
        "enc",
        ENCODER,
        true,
        false,
        fmt,
        emit,
    )?;
    emit(f32s(
        "enc.ln.scale",
        vec![ENCODER.model],
        &src.get(&format!("{e}encoder_ln/scale"))?,
    ))?;
    emit(f32s(
        "enc.ln.bias",
        vec![ENCODER.model],
        &src.get(&format!("{e}encoder_ln/bias"))?,
    ))?;

    let embed = src.get(&format!("{d}decoder_embedding/embedding/embedding"))?;
    ensure!(embed.len() == config::VOCAB * TEMPORAL.model);
    for m in matrix("embed", config::VOCAB, TEMPORAL.model, &embed, fmt) {
        emit(m)?;
    }
    stack(
        &src,
        &format!("{d}temporal_body/transformer/"),
        "tmp",
        TEMPORAL,
        true,
        true,
        fmt,
        emit,
    )?;

    let adapter = transpose(
        &src.get(&format!("{d}depth_body/depth_input_adapter/kernel"))?,
        TEMPORAL.model,
        DEPTH.model,
    );
    for m in matrix("dep.adapter", DEPTH.model, TEMPORAL.model, &adapter, fmt) {
        emit(m)?;
    }
    stack(
        &src,
        &format!("{d}depth_body/transformer/"),
        "dep",
        DEPTH,
        false,
        false,
        fmt,
        emit,
    )?;
    emit(f32s(
        "dep.ln.scale",
        vec![DEPTH.model],
        &src.get(&format!("{d}depth_body/final_ln/scale"))?,
    ))?;
    emit(f32s(
        "dep.ln.bias",
        vec![DEPTH.model],
        &src.get(&format!("{d}depth_body/final_ln/bias"))?,
    ))?;
    let logits = transpose(
        &src.get(&format!("{d}depth_body/to_logits/kernel"))?,
        DEPTH.model,
        config::VOCAB,
    );
    for m in matrix("dep.logits", config::VOCAB, DEPTH.model, &logits, fmt) {
        emit(m)?;
    }
    emit(f32s(
        "dep.logits_bias",
        vec![config::VOCAB],
        &src.get(&format!("{d}depth_body/to_logits/bias"))?,
    ))?;
    Ok(())
}

/// Emits the SpectroStream codec (decoder, encoder, first `levels` RVQ
/// codebooks) with Google's names minus `params/`, in f32 or f16.
pub fn convert_codec(
    decoder: &Store,
    encoder: &Store,
    levels: usize,
    half: bool,
    emit: &mut dyn FnMut(Out) -> Result<()>,
) -> Result<()> {
    for (store, part) in [(decoder, "decoder/"), (encoder, "encoder/")] {
        let mut names: Vec<&String> = store
            .names()
            .filter(|n| n.starts_with(&format!("params/{part}")))
            .collect();
        names.sort();
        for n in names {
            let v = store.f32(n)?;
            let shape = store.shape(n)?.to_vec();
            let name = n.trim_start_matches("params/");
            emit(if half && name.ends_with("/kernel") {
                f16s(name, shape, &v)
            } else {
                f32s(name, shape, &v)
            })?;
        }
    }
    let rvq = decoder.f32("params/quantizer/embedding")?;
    let per = 1024 * 256;
    emit(f32s(
        "quantizer/embedding",
        vec![levels, 1024, 256],
        &rvq[..levels * per],
    ))?;
    Ok(())
}

/// Writes tensors into safetensors shards of at most `max_bytes` each plus a
/// Hugging Face style index. Returns the shard file names.
pub struct ShardWriter<'p> {
    dir: &'p Path,
    stem: String,
    max_bytes: usize,
    pending: Vec<Out>,
    pending_bytes: usize,
    written: Vec<(String, Vec<String>)>,
    meta: HashMap<String, String>,
}

impl<'p> ShardWriter<'p> {
    pub fn new(dir: &'p Path, stem: &str, max_bytes: usize, meta: HashMap<String, String>) -> Self {
        Self {
            dir,
            stem: stem.into(),
            max_bytes,
            pending: Vec::new(),
            pending_bytes: 0,
            written: Vec::new(),
            meta,
        }
    }

    pub fn push(&mut self, t: Out) -> Result<()> {
        if self.pending_bytes + t.data.len() > self.max_bytes && !self.pending.is_empty() {
            self.flush()?;
        }
        self.pending_bytes += t.data.len();
        self.pending.push(t);
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let tmp = format!("{}.part{}.safetensors", self.stem, self.written.len());
        let names = self.pending.iter().map(|t| t.name.clone()).collect();
        safetensors::serialize_to_file(
            self.pending.iter().map(|t| (t.name.clone(), t)),
            Some(self.meta.clone()),
            &self.dir.join(&tmp),
        )?;
        self.written.push((tmp, names));
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
    }

    /// Finishes the last shard, renames to `stem-0000i-of-0000n.safetensors`
    /// (or `stem.safetensors` when one shard) and writes the index.
    pub fn finish(mut self) -> Result<Vec<String>> {
        if !self.pending.is_empty() {
            self.flush()?;
        }
        let n = self.written.len();
        let mut map = serde_json::Map::new();
        let mut files = Vec::new();
        for (i, (tmp, names)) in self.written.iter().enumerate() {
            let fname = if n == 1 {
                format!("{}.safetensors", self.stem)
            } else {
                format!("{}-{:05}-of-{:05}.safetensors", self.stem, i + 1, n)
            };
            std::fs::rename(self.dir.join(tmp), self.dir.join(&fname))?;
            for t in names {
                map.insert(t.clone(), serde_json::Value::String(fname.clone()));
            }
            files.push(fname);
        }
        if n > 1 {
            let index = serde_json::json!({ "metadata": self.meta, "weight_map": map });
            std::fs::write(
                self.dir
                    .join(format!("{}.safetensors.index.json", self.stem)),
                serde_json::to_string_pretty(&index)?,
            )?;
        }
        Ok(files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(seed: u32) -> Vec<f32> {
        let mut x = seed;
        (0..BLOCK)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn q4_layout_matches_the_gpu_unpacking() {
        let n: [u8; BLOCK] = std::array::from_fn(|i| (i % 16) as u8);
        let p = pack_q4(&n);
        // Word k: low nibbles hold 8k..8k+3, high nibbles 8k+4..8k+7.
        for k in 0..4 {
            let w = u32::from_le_bytes([p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]]);
            for j in 0..4 {
                assert_eq!((w >> (8 * j)) & 0xf, n[8 * k + j] as u32);
                assert_eq!((w >> (8 * j + 4)) & 0xf, n[8 * k + 4 + j] as u32);
            }
        }
    }

    #[test]
    fn quantized_blocks_stay_close() {
        for seed in 0..50 {
            let w = block(seed);
            let amax = w.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let (s, q) = q8_block(&w);
            for (x, q) in w.iter().zip(q) {
                assert!((x - q as f32 / 127.0 * s.to_f32()).abs() <= amax / 127.0 + 1e-3);
            }
            let (s, n) = q4_block(&w);
            for (x, n) in w.iter().zip(n) {
                assert!((x - (n as f32 - 8.0) * s.to_f32()).abs() <= amax / 7.0 + 1e-3);
            }
        }
    }

    #[test]
    fn recipe_picks_the_longest_prefix() {
        let r = Recipe::parse("q4,dep=q8,dep.logits=f16").unwrap();
        assert_eq!(r.format_for("enc.0.sa.qkv"), Format::Q4);
        assert_eq!(r.format_for("dep.3.ff.w1"), Format::Q8);
        assert_eq!(r.format_for("dep.logits"), Format::F16);
        assert!(Recipe::parse("q4,dep").is_err());
    }
}
