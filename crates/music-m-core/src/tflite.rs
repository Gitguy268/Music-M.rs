//! A small TensorFlow Lite interpreter in plain Rust, covering the float ops
//! that Google's MusicCoCa graphs use. It reads `.tflite` files unchanged
//! (flatbuffer schema field offsets from tensorflow/lite/schema, Apache-2.0)
//! and runs on any target, wasm included.

use anyhow::{Context, Result, anyhow, bail, ensure};
use std::borrow::Cow;

// ---------------------------------------------------------------------------
// Flatbuffer reading
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Table<'a> {
    buf: &'a [u8],
    pos: usize,
}

fn u16_at(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}
fn u32_at(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], p: usize) -> u64 {
    u64::from_le_bytes(b[p..p + 8].try_into().unwrap())
}

impl<'a> Table<'a> {
    fn root(buf: &'a [u8]) -> Self {
        Table {
            buf,
            pos: u32_at(buf, 0) as usize,
        }
    }
    /// Absolute position of field `fo` (its vtable offset), if present.
    fn field(&self, fo: usize) -> Option<usize> {
        let vt = (self.pos as i64
            - i32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap()) as i64)
            as usize;
        let vt_len = u16_at(self.buf, vt) as usize;
        if fo >= vt_len {
            return None;
        }
        let off = u16_at(self.buf, vt + fo) as usize;
        if off == 0 { None } else { Some(self.pos + off) }
    }
    fn deref(&self, p: usize) -> usize {
        p + u32_at(self.buf, p) as usize
    }
    fn table(&self, fo: usize) -> Option<Table<'a>> {
        self.field(fo).map(|p| Table {
            buf: self.buf,
            pos: self.deref(p),
        })
    }
    fn u8(&self, fo: usize, d: u8) -> u8 {
        self.field(fo).map_or(d, |p| self.buf[p])
    }
    fn i32(&self, fo: usize, d: i32) -> i32 {
        self.field(fo).map_or(d, |p| u32_at(self.buf, p) as i32)
    }
    fn u32(&self, fo: usize, d: u32) -> u32 {
        self.field(fo).map_or(d, |p| u32_at(self.buf, p))
    }
    fn u64(&self, fo: usize, d: u64) -> u64 {
        self.field(fo).map_or(d, |p| u64_at(self.buf, p))
    }
    fn f32(&self, fo: usize, d: f32) -> f32 {
        self.field(fo)
            .map_or(d, |p| f32::from_bits(u32_at(self.buf, p)))
    }
    fn bool(&self, fo: usize) -> bool {
        self.u8(fo, 0) != 0
    }
    /// (start, len) of a vector field.
    fn vector(&self, fo: usize) -> Option<(usize, usize)> {
        self.field(fo).map(|p| {
            let v = self.deref(p);
            (v + 4, u32_at(self.buf, v) as usize)
        })
    }
    fn i32s(&self, fo: usize) -> Vec<i32> {
        self.vector(fo).map_or(Vec::new(), |(s, n)| {
            (0..n).map(|i| u32_at(self.buf, s + 4 * i) as i32).collect()
        })
    }
    fn tables(&self, fo: usize) -> Vec<Table<'a>> {
        self.vector(fo).map_or(Vec::new(), |(s, n)| {
            (0..n)
                .map(|i| Table {
                    buf: self.buf,
                    pos: self.deref(s + 4 * i),
                })
                .collect()
        })
    }
    fn string(&self, fo: usize) -> String {
        self.vector(fo).map_or(String::new(), |(s, n)| {
            String::from_utf8_lossy(&self.buf[s..s + n]).into_owned()
        })
    }
}

// ---------------------------------------------------------------------------
// Tensors
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Data<'a> {
    F32(Cow<'a, [f32]>),
    I32(Cow<'a, [i32]>),
    Bool(Vec<bool>),
    /// Interleaved re, im.
    C64(Vec<f32>),
}

#[derive(Clone, Debug)]
pub struct Tensor<'a> {
    pub shape: Vec<usize>,
    pub data: Data<'a>,
}

impl<'a> Tensor<'a> {
    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Self {
        Tensor {
            shape,
            data: Data::F32(Cow::Owned(v)),
        }
    }
    pub fn i32(shape: Vec<usize>, v: Vec<i32>) -> Self {
        Tensor {
            shape,
            data: Data::I32(Cow::Owned(v)),
        }
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn as_f32(&self) -> Result<&[f32]> {
        match &self.data {
            Data::F32(v) => Ok(v),
            d => bail!("expected f32, got {}", kind(d)),
        }
    }
    pub fn as_i32(&self) -> Result<&[i32]> {
        match &self.data {
            Data::I32(v) => Ok(v),
            d => bail!("expected i32, got {}", kind(d)),
        }
    }
    fn as_bool(&self) -> Result<&[bool]> {
        match &self.data {
            Data::Bool(v) => Ok(v),
            d => bail!("expected bool, got {}", kind(d)),
        }
    }
    fn to_owned_static(&self) -> Tensor<'static> {
        let data = match &self.data {
            Data::F32(v) => Data::F32(Cow::Owned(v.to_vec())),
            Data::I32(v) => Data::I32(Cow::Owned(v.to_vec())),
            Data::Bool(v) => Data::Bool(v.clone()),
            Data::C64(v) => Data::C64(v.clone()),
        };
        Tensor {
            shape: self.shape.clone(),
            data,
        }
    }
    /// Generic element gather by flat index (for layout ops).
    fn gather_flat(&self, idx: &[usize], shape: Vec<usize>) -> Tensor<'static> {
        let data = match &self.data {
            Data::F32(v) => Data::F32(Cow::Owned(idx.iter().map(|&i| v[i]).collect())),
            Data::I32(v) => Data::I32(Cow::Owned(idx.iter().map(|&i| v[i]).collect())),
            Data::Bool(v) => Data::Bool(idx.iter().map(|&i| v[i]).collect()),
            Data::C64(v) => Data::C64(idx.iter().flat_map(|&i| [v[2 * i], v[2 * i + 1]]).collect()),
        };
        Tensor { shape, data }
    }
}

fn kind(d: &Data) -> &'static str {
    match d {
        Data::F32(_) => "f32",
        Data::I32(_) => "i32",
        Data::Bool(_) => "bool",
        Data::C64(_) => "complex64",
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn norm_axis(axis: i32, rank: usize) -> usize {
    if axis < 0 {
        (axis + rank as i32) as usize
    } else {
        axis as usize
    }
}

/// Numpy broadcasting: output shape and, per input, flat source indices.
fn broadcast(shapes: &[&[usize]]) -> Result<(Vec<usize>, Vec<Vec<usize>>)> {
    let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; rank];
    for s in shapes {
        for (i, &d) in s.iter().enumerate() {
            let o = &mut out[rank - s.len() + i];
            if *o == 1 {
                *o = d;
            } else if d != 1 && d != *o {
                bail!("cannot broadcast {shapes:?}");
            }
        }
    }
    let n: usize = out.iter().product();
    let idx = shapes
        .iter()
        .map(|s| {
            if s.iter().product::<usize>() == n && s.len() == rank {
                return (0..n).collect();
            }
            let st = strides(s);
            let pad = rank - s.len();
            let mut v = Vec::with_capacity(n);
            let mut coord = vec![0usize; rank];
            for _ in 0..n {
                let mut f = 0;
                for (i, &d) in s.iter().enumerate() {
                    if d != 1 {
                        f += coord[pad + i] * st[i];
                    }
                }
                v.push(f);
                for a in (0..rank).rev() {
                    coord[a] += 1;
                    if coord[a] < out[a] {
                        break;
                    }
                    coord[a] = 0;
                }
            }
            v
        })
        .collect();
    Ok((out, idx))
}

fn activation(v: &mut [f32], act: u8) -> Result<()> {
    match act {
        0 => {}
        1 => v.iter_mut().for_each(|x| *x = x.max(0.0)),
        3 => v.iter_mut().for_each(|x| *x = x.clamp(0.0, 6.0)),
        4 => v.iter_mut().for_each(|x| *x = x.tanh()),
        a => bail!("fused activation {a} not supported"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

struct TensorInfo {
    shape: Vec<usize>,
    ty: u8,
    buffer: u32,
    name: String,
}

struct Op<'a> {
    code: i32,
    inputs: Vec<i32>,
    outputs: Vec<i32>,
    options: Option<Table<'a>>,
}

struct Subgraph<'a> {
    tensors: Vec<TensorInfo>,
    inputs: Vec<i32>,
    outputs: Vec<i32>,
    ops: Vec<Op<'a>>,
}

pub struct Model<'a> {
    buf: &'a [u8],
    subgraphs: Vec<Subgraph<'a>>,
    buffers: Vec<(usize, usize)>,
}

impl<'a> Model<'a> {
    pub fn parse(buf: &'a [u8]) -> Result<Self> {
        ensure!(buf.len() > 8 && &buf[4..8] == b"TFL3", "not a TFLite file");
        let m = Table::root(buf);
        let codes: Vec<i32> = m
            .tables(6)
            .iter()
            .map(|c| (c.u8(4, 0) as i32).max(c.i32(10, 0)))
            .collect();
        let buffers = m
            .tables(12)
            .iter()
            .map(|b| {
                let off = b.u64(6, 0) as usize;
                if off > 1 {
                    (off, b.u64(8, 0) as usize)
                } else {
                    b.vector(4).unwrap_or((0, 0))
                }
            })
            .collect();
        let subgraphs = m
            .tables(8)
            .iter()
            .map(|g| Subgraph {
                tensors: g
                    .tables(4)
                    .iter()
                    .map(|t| TensorInfo {
                        shape: t.i32s(4).iter().map(|&d| d.max(0) as usize).collect(),
                        ty: t.u8(6, 0),
                        buffer: t.u32(8, 0),
                        name: t.string(10),
                    })
                    .collect(),
                inputs: g.i32s(6),
                outputs: g.i32s(8),
                ops: g
                    .tables(10)
                    .iter()
                    .map(|o| Op {
                        code: codes[o.u32(4, 0) as usize],
                        inputs: o.i32s(6),
                        outputs: o.i32s(8),
                        options: o.table(12),
                    })
                    .collect(),
            })
            .collect();
        Ok(Model {
            buf,
            subgraphs,
            buffers,
        })
    }

    /// Input and output shapes of the main graph.
    pub fn io_shapes(&self) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let g = &self.subgraphs[0];
        let s = |ids: &[i32]| {
            ids.iter()
                .map(|&i| g.tensors[i as usize].shape.clone())
                .collect()
        };
        (s(&g.inputs), s(&g.outputs))
    }

    fn constant(&self, info: &TensorInfo) -> Option<Tensor<'a>> {
        let (start, len) = *self.buffers.get(info.buffer as usize)?;
        if len == 0 {
            return None;
        }
        let bytes = &self.buf[start..start + len];
        let shape = info.shape.clone();
        let data = match info.ty {
            0 => Data::F32(match bytemuck::try_cast_slice(bytes) {
                Ok(v) => Cow::Borrowed(v),
                Err(_) => Cow::Owned(
                    bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                ),
            }),
            2 => Data::I32(match bytemuck::try_cast_slice(bytes) {
                Ok(v) => Cow::Borrowed(v),
                Err(_) => Cow::Owned(
                    bytes
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                ),
            }),
            4 => Data::I32(Cow::Owned(
                bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32)
                    .collect(),
            )),
            6 => Data::Bool(bytes.iter().map(|&b| b != 0).collect()),
            _ => return None,
        };
        Some(Tensor { shape, data })
    }

    /// Runs the main graph.
    pub fn run(&self, inputs: Vec<Tensor<'a>>) -> Result<Vec<Tensor<'a>>> {
        self.run_subgraph(0, inputs)
    }

    fn run_subgraph(&self, gi: usize, inputs: Vec<Tensor<'a>>) -> Result<Vec<Tensor<'a>>> {
        let g = &self.subgraphs[gi];
        ensure!(
            inputs.len() == g.inputs.len(),
            "subgraph {gi}: {} inputs, got {}",
            g.inputs.len(),
            inputs.len()
        );
        let mut vals: Vec<Option<Tensor<'a>>> = vec![None; g.tensors.len()];
        for (&i, t) in g.inputs.iter().zip(inputs) {
            vals[i as usize] = Some(t);
        }
        for (n, op) in g.ops.iter().enumerate() {
            let ins: Vec<Option<Tensor<'a>>> = op
                .inputs
                .iter()
                .map(|&i| {
                    if i < 0 {
                        return None;
                    }
                    let i = i as usize;
                    vals[i].clone().or_else(|| self.constant(&g.tensors[i]))
                })
                .collect();
            let outs = self.eval(gi, op, ins).with_context(|| {
                let name = op
                    .outputs
                    .first()
                    .map(|&o| g.tensors[o as usize].name.as_str())
                    .unwrap_or("");
                format!("subgraph {gi} op {n} (code {}) -> {name}", op.code)
            })?;
            for (&o, t) in op.outputs.iter().zip(outs) {
                vals[o as usize] = Some(t);
            }
        }
        g.outputs
            .iter()
            .map(|&o| {
                vals[o as usize]
                    .clone()
                    .or_else(|| self.constant(&g.tensors[o as usize]))
                    .ok_or_else(|| anyhow!("output {o} not computed"))
            })
            .collect()
    }

    fn eval(
        &self,
        gi: usize,
        op: &Op<'a>,
        ins: Vec<Option<Tensor<'a>>>,
    ) -> Result<Vec<Tensor<'a>>> {
        let g = &self.subgraphs[gi];
        let inp = |i: usize| -> Result<&Tensor<'a>> {
            ins.get(i)
                .and_then(|t| t.as_ref())
                .ok_or_else(|| anyhow!("missing input {i}"))
        };
        let opt = op.options;
        let o_i32 = |fo: usize, d: i32| opt.map_or(d, |t| t.i32(fo, d));
        let o_u8 = |fo: usize| opt.map_or(0, |t| t.u8(fo, 0));
        let out_ty = op
            .outputs
            .first()
            .map(|&o| g.tensors[o as usize].ty)
            .unwrap_or(0);
        let one = |t: Tensor<'a>| Ok(vec![t]);
        match op.code {
            // ADD, MUL, SUB, DIV, MAXIMUM, MINIMUM
            0 | 18 | 41 | 42 | 55 | 57 => {
                let (a, b) = (inp(0)?, inp(1)?);
                let (shape, idx) = broadcast(&[&a.shape, &b.shape])?;
                let act = if matches!(op.code, 0 | 18 | 41 | 42) {
                    o_u8(4)
                } else {
                    0
                };
                match (&a.data, &b.data) {
                    (Data::F32(x), Data::F32(y)) => {
                        let f: fn(f32, f32) -> f32 = match op.code {
                            0 => |a, b| a + b,
                            18 => |a, b| a * b,
                            41 => |a, b| a - b,
                            42 => |a, b| a / b,
                            55 => f32::max,
                            _ => f32::min,
                        };
                        let mut v: Vec<f32> = idx[0]
                            .iter()
                            .zip(&idx[1])
                            .map(|(&i, &j)| f(x[i], y[j]))
                            .collect();
                        activation(&mut v, act)?;
                        one(Tensor::f32(shape, v))
                    }
                    (Data::I32(x), Data::I32(y)) => {
                        let f: fn(i32, i32) -> i32 = match op.code {
                            0 => |a, b| a.wrapping_add(b),
                            18 => |a, b| a.wrapping_mul(b),
                            41 => |a, b| a.wrapping_sub(b),
                            42 => |a, b| a / b,
                            55 => |a, b| a.max(b),
                            _ => |a, b| a.min(b),
                        };
                        one(Tensor::i32(
                            shape,
                            idx[0]
                                .iter()
                                .zip(&idx[1])
                                .map(|(&i, &j)| f(x[i], y[j]))
                                .collect(),
                        ))
                    }
                    _ => bail!("binary op on {} and {}", kind(&a.data), kind(&b.data)),
                }
            }
            // GREATER, GREATER_EQUAL, LESS
            61 | 62 | 58 => {
                let (a, b) = (inp(0)?, inp(1)?);
                let (shape, idx) = broadcast(&[&a.shape, &b.shape])?;
                let cmp = |x: f64, y: f64| match op.code {
                    61 => x > y,
                    62 => x >= y,
                    _ => x < y,
                };
                let get = |t: &Tensor, i: usize| -> f64 {
                    match &t.data {
                        Data::F32(v) => v[i] as f64,
                        Data::I32(v) => v[i] as f64,
                        _ => f64::NAN,
                    }
                };
                let v = idx[0]
                    .iter()
                    .zip(&idx[1])
                    .map(|(&i, &j)| cmp(get(a, i), get(b, j)))
                    .collect();
                one(Tensor {
                    shape,
                    data: Data::Bool(v),
                })
            }
            // SELECT_V2
            123 => {
                let (c, x, y) = (inp(0)?, inp(1)?, inp(2)?);
                let (shape, idx) = broadcast(&[&c.shape, &x.shape, &y.shape])?;
                let cv = c.as_bool()?;
                match (&x.data, &y.data) {
                    (Data::F32(a), Data::F32(b)) => one(Tensor::f32(
                        shape,
                        (0..idx[0].len())
                            .map(|k| {
                                if cv[idx[0][k]] {
                                    a[idx[1][k]]
                                } else {
                                    b[idx[2][k]]
                                }
                            })
                            .collect(),
                    )),
                    (Data::I32(a), Data::I32(b)) => one(Tensor::i32(
                        shape,
                        (0..idx[0].len())
                            .map(|k| {
                                if cv[idx[0][k]] {
                                    a[idx[1][k]]
                                } else {
                                    b[idx[2][k]]
                                }
                            })
                            .collect(),
                    )),
                    _ => bail!("select on mixed types"),
                }
            }
            // Unary float ops: TANH, EXP, SIN, SQRT, RSQRT, LOG, SQUARE, COS, GELU, NEG, ABS
            28 | 47 | 66 | 75 | 76 | 73 | 92 | 108 | 150 | 59 | 101 => {
                let a = inp(0)?;
                let approx = o_u8(4) != 0;
                let f = |x: f32| -> f32 {
                    match op.code {
                        28 => x.tanh(),
                        47 => x.exp(),
                        66 => x.sin(),
                        75 => x.sqrt(),
                        76 => 1.0 / x.sqrt(),
                        73 => x.ln(),
                        92 => x * x,
                        108 => x.cos(),
                        59 => -x,
                        101 => x.abs(),
                        _ => {
                            if approx {
                                0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
                            } else {
                                (0.5 * x as f64
                                    * (1.0 + libm::erf(x as f64 / std::f64::consts::SQRT_2)))
                                    as f32
                            }
                        }
                    }
                };
                match &a.data {
                    Data::F32(v) => one(Tensor::f32(
                        a.shape.clone(),
                        v.iter().map(|&x| f(x)).collect(),
                    )),
                    Data::I32(v) if op.code == 59 => {
                        one(Tensor::i32(a.shape.clone(), v.iter().map(|x| -x).collect()))
                    }
                    Data::I32(v) if op.code == 101 => one(Tensor::i32(
                        a.shape.clone(),
                        v.iter().map(|x| x.abs()).collect(),
                    )),
                    d => bail!("unary op on {}", kind(d)),
                }
            }
            // CAST
            53 => {
                let a = inp(0)?;
                let vals: Vec<f64> = match &a.data {
                    Data::F32(v) => v.iter().map(|&x| x as f64).collect(),
                    Data::I32(v) => v.iter().map(|&x| x as f64).collect(),
                    Data::Bool(v) => v.iter().map(|&x| x as u8 as f64).collect(),
                    Data::C64(_) => bail!("cast from complex"),
                };
                let data = match out_ty {
                    0 => Data::F32(Cow::Owned(vals.iter().map(|&x| x as f32).collect())),
                    2 | 4 => Data::I32(Cow::Owned(vals.iter().map(|&x| x as i32).collect())),
                    6 => Data::Bool(vals.iter().map(|&x| x != 0.0).collect()),
                    t => bail!("cast to type {t}"),
                };
                one(Tensor {
                    shape: a.shape.clone(),
                    data,
                })
            }
            // RESHAPE
            22 => {
                let a = inp(0)?;
                let mut target: Vec<i64> = match ins.get(1).and_then(|t| t.as_ref()) {
                    Some(t) => t.as_i32()?.iter().map(|&d| d as i64).collect(),
                    None => opt
                        .map(|t| t.i32s(4))
                        .unwrap_or_default()
                        .iter()
                        .map(|&d| d as i64)
                        .collect(),
                };
                if target.is_empty() && a.numel() != 1 {
                    target = g.tensors[op.outputs[0] as usize]
                        .shape
                        .iter()
                        .map(|&d| d as i64)
                        .collect();
                }
                let known: i64 = target.iter().filter(|&&d| d >= 0).product();
                let shape = target
                    .iter()
                    .map(|&d| {
                        if d < 0 {
                            a.numel() / known.max(1) as usize
                        } else {
                            d as usize
                        }
                    })
                    .collect::<Vec<_>>();
                ensure!(
                    shape.iter().product::<usize>() == a.numel(),
                    "reshape {:?} -> {:?}",
                    a.shape,
                    shape
                );
                let mut t = a.clone();
                t.shape = shape;
                one(t)
            }
            // TRANSPOSE
            39 => {
                let a = inp(0)?;
                let perm: Vec<usize> = inp(1)?.as_i32()?.iter().map(|&p| p as usize).collect();
                let shape: Vec<usize> = perm.iter().map(|&p| a.shape[p]).collect();
                let st = strides(&a.shape);
                let n = a.numel();
                let mut idx = Vec::with_capacity(n);
                let mut coord = vec![0usize; shape.len()];
                for _ in 0..n {
                    idx.push(coord.iter().zip(&perm).map(|(&c, &p)| c * st[p]).sum());
                    for d in (0..shape.len()).rev() {
                        coord[d] += 1;
                        if coord[d] < shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                one(a.gather_flat(&idx, shape))
            }
            // FULLY_CONNECTED
            9 => {
                let (x, w) = (inp(0)?, inp(1)?);
                let (xv, wv) = (x.as_f32()?, w.as_f32()?);
                let (n, k) = (w.shape[0], w.shape[1]);
                let m = x.numel() / k;
                let bias = ins
                    .get(2)
                    .and_then(|t| t.as_ref())
                    .map(|t| t.as_f32())
                    .transpose()?;
                let mut out = vec![0.0f32; m * n];
                crate::ops::par_chunks(&mut out, n, |start, row| {
                    let r = start / n;
                    let xr = &xv[r * k..(r + 1) * k];
                    for (j, o) in row.iter_mut().enumerate() {
                        *o = crate::ops::dot(xr, &wv[j * k..(j + 1) * k])
                            + bias.map_or(0.0, |b| b[j]);
                    }
                });
                activation(&mut out, o_u8(4))?;
                let shape = if opt.is_some_and(|t| t.bool(8)) {
                    let mut s = x.shape.clone();
                    *s.last_mut().unwrap() = n;
                    s
                } else {
                    vec![m, n]
                };
                one(Tensor::f32(shape, out))
            }
            // BATCH_MATMUL
            126 => {
                let (a, b) = (inp(0)?, inp(1)?);
                let (adj_x, adj_y) = (
                    opt.is_some_and(|t| t.bool(4)),
                    opt.is_some_and(|t| t.bool(6)),
                );
                let (ra, rb) = (a.shape.len(), b.shape.len());
                let (am, ak) = (a.shape[ra - 2], a.shape[ra - 1]);
                let (bk, bn) = (b.shape[rb - 2], b.shape[rb - 1]);
                let (m, k) = if adj_x { (ak, am) } else { (am, ak) };
                let (k2, n) = if adj_y { (bn, bk) } else { (bk, bn) };
                ensure!(k == k2, "batch_matmul inner dims {k} vs {k2}");
                let (batch, idx) = broadcast(&[&a.shape[..ra - 2], &b.shape[..rb - 2]])?;
                let (av, bv) = (a.as_f32()?, b.as_f32()?);
                let nb = idx[0].len().max(1);
                ensure!(
                    av.len() == a.numel()
                        && bv.len() == b.numel()
                        && idx[0].iter().all(|&i| (i + 1) * am * ak <= av.len())
                        && idx[1].iter().all(|&i| (i + 1) * bk * bn <= bv.len()),
                    "batch_matmul shapes {:?} x {:?} (data {} / {})",
                    a.shape,
                    b.shape,
                    av.len(),
                    bv.len()
                );
                let mut out = vec![0.0f32; nb * m * n];
                // Pre-transpose B to [n][k] per batch for contiguous dots.
                crate::ops::par_chunks(&mut out, m * n, |start, ob| {
                    let bi = start / (m * n);
                    let (ia, ib) = if idx[0].is_empty() {
                        (0, 0)
                    } else {
                        (idx[0][bi], idx[1][bi])
                    };
                    let pa = &av[ia * am * ak..(ia + 1) * am * ak];
                    let pb = &bv[ib * bk * bn..(ib + 1) * bk * bn];
                    let arow: Vec<f32> = if adj_x {
                        (0..m * k).map(|t| pa[(t % k) * ak + t / k]).collect()
                    } else {
                        pa.to_vec()
                    };
                    let bcol: Vec<f32> = if adj_y {
                        pb.to_vec()
                    } else {
                        (0..n * k).map(|t| pb[(t % k) * bn + t / k]).collect()
                    };
                    for i in 0..m {
                        for j in 0..n {
                            ob[i * n + j] = crate::ops::dot(
                                &arow[i * k..(i + 1) * k],
                                &bcol[j * k..(j + 1) * k],
                            );
                        }
                    }
                });
                let mut shape = batch;
                shape.extend([m, n]);
                one(Tensor::f32(shape, out))
            }
            // SOFTMAX
            25 => {
                let a = inp(0)?;
                let beta = opt.map_or(1.0, |t| t.f32(4, 1.0));
                let d = *a.shape.last().unwrap();
                let mut v = a.as_f32()?.to_vec();
                for row in v.chunks_mut(d) {
                    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut s = 0.0f32;
                    for x in row.iter_mut() {
                        *x = ((*x - mx) * beta).exp();
                        s += *x;
                    }
                    row.iter_mut().for_each(|x| *x /= s);
                }
                one(Tensor::f32(a.shape.clone(), v))
            }
            // SUM, REDUCE_MAX, MEAN
            74 | 82 | 40 => {
                let a = inp(0)?;
                let rank = a.shape.len();
                let axes: Vec<usize> = inp(1)?
                    .as_i32()?
                    .iter()
                    .map(|&x| norm_axis(x, rank))
                    .collect();
                let keep = opt.is_some_and(|t| t.bool(4));
                let out_full: Vec<usize> = a
                    .shape
                    .iter()
                    .enumerate()
                    .map(|(i, &d)| if axes.contains(&i) { 1 } else { d })
                    .collect();
                let on: usize = out_full.iter().product();
                let ost = strides(&out_full);
                let st = strides(&a.shape);
                let count = a.numel() / on.max(1);
                let target = |flat: usize| -> usize {
                    let mut o = 0;
                    for d in 0..rank {
                        let c = flat / st[d] % a.shape[d];
                        if !axes.contains(&d) {
                            o += c * ost[d];
                        }
                    }
                    o
                };
                let shape: Vec<usize> = if keep {
                    out_full.clone()
                } else {
                    a.shape
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !axes.contains(i))
                        .map(|(_, &d)| d)
                        .collect()
                };
                match &a.data {
                    Data::F32(v) => {
                        let mut acc = vec![
                            if op.code == 82 {
                                f32::NEG_INFINITY
                            } else {
                                0.0
                            };
                            on
                        ];
                        let mut acc64 = vec![0.0f64; on];
                        for (i, &x) in v.iter().enumerate() {
                            let t = target(i);
                            if op.code == 82 {
                                acc[t] = acc[t].max(x);
                            } else {
                                acc64[t] += x as f64;
                            }
                        }
                        if op.code != 82 {
                            let div = if op.code == 40 { count as f64 } else { 1.0 };
                            acc = acc64.iter().map(|&s| (s / div) as f32).collect();
                        }
                        one(Tensor::f32(shape, acc))
                    }
                    Data::I32(v) => {
                        let mut acc = vec![if op.code == 82 { i32::MIN } else { 0 }; on];
                        for (i, &x) in v.iter().enumerate() {
                            let t = target(i);
                            acc[t] = if op.code == 82 {
                                acc[t].max(x)
                            } else {
                                acc[t] + x
                            };
                        }
                        if op.code == 40 {
                            acc.iter_mut().for_each(|s| *s /= count as i32);
                        }
                        one(Tensor::i32(shape, acc))
                    }
                    d => bail!("reduce on {}", kind(d)),
                }
            }
            // CONCATENATION, PACK
            2 | 83 => {
                let parts: Vec<&Tensor> = (0..ins.len()).map(inp).collect::<Result<_>>()?;
                let pack = op.code == 83;
                let rank = parts[0].shape.len() + pack as usize;
                let axis = norm_axis(if pack { o_i32(6, 0) } else { o_i32(4, 0) }, rank);
                let shapes: Vec<Vec<usize>> = parts
                    .iter()
                    .map(|p| {
                        let mut s = p.shape.clone();
                        if pack {
                            s.insert(axis, 1);
                        }
                        s
                    })
                    .collect();
                let outer: usize = shapes[0][..axis].iter().product();
                let mut shape = shapes[0].clone();
                shape[axis] = shapes.iter().map(|s| s[axis]).sum();
                let inner = |s: &Vec<usize>| s[axis..].iter().product::<usize>();
                let mut res: Vec<Tensor> = Vec::new();
                // Build by flat gather over a concatenated source.
                let mut srcs = Vec::new();
                let mut base = 0;
                for (p, s) in parts.iter().zip(&shapes) {
                    srcs.push((base, inner(s)));
                    base += p.numel();
                }
                let mut idx = Vec::with_capacity(base);
                for o in 0..outer {
                    for &(b, w) in &srcs {
                        idx.extend((0..w).map(|i| b + o * w + i));
                    }
                }
                let joined = match &parts[0].data {
                    Data::F32(_) => Data::F32(Cow::Owned(
                        parts
                            .iter()
                            .map(|p| p.as_f32())
                            .collect::<Result<Vec<_>>>()?
                            .concat(),
                    )),
                    Data::I32(_) => Data::I32(Cow::Owned(
                        parts
                            .iter()
                            .map(|p| p.as_i32())
                            .collect::<Result<Vec<_>>>()?
                            .concat(),
                    )),
                    Data::Bool(_) => Data::Bool(
                        parts
                            .iter()
                            .map(|p| p.as_bool())
                            .collect::<Result<Vec<_>>>()?
                            .concat(),
                    ),
                    Data::C64(_) => bail!("concat of complex"),
                };
                let all = Tensor {
                    shape: vec![base],
                    data: joined,
                };
                res.push(all.gather_flat(&idx, shape));
                Ok(res)
            }
            // SLICE, STRIDED_SLICE
            65 | 45 => {
                let a = inp(0)?;
                let rank = a.shape.len();
                let begin = inp(1)?.as_i32()?.to_vec();
                let (mut b, mut e, mut s) = (vec![0i64; rank], vec![0i64; rank], vec![1i64; rank]);
                let mut shrink = vec![false; rank];
                if op.code == 65 {
                    let size = inp(2)?.as_i32()?;
                    for d in 0..rank {
                        b[d] = begin[d] as i64;
                        e[d] = if size[d] < 0 {
                            a.shape[d] as i64
                        } else {
                            b[d] + size[d] as i64
                        };
                    }
                } else {
                    let end = inp(2)?.as_i32()?;
                    let st = inp(3)?.as_i32()?;
                    let (bm, em, elm, nam, sm) = (
                        o_i32(4, 0),
                        o_i32(6, 0),
                        o_i32(8, 0),
                        o_i32(10, 0),
                        o_i32(12, 0),
                    );
                    ensure!(
                        elm == 0 && nam == 0,
                        "strided_slice ellipsis/new-axis masks not supported"
                    );
                    let offset = opt.is_some_and(|t| t.bool(14));
                    for d in 0..rank {
                        let dim = a.shape[d] as i64;
                        s[d] = if d < st.len() { st[d] as i64 } else { 1 };
                        let fix = |v: i64| if v < 0 { v + dim } else { v };
                        let mut bb = if d < begin.len() { begin[d] as i64 } else { 0 };
                        let mut ee = if d < end.len() { end[d] as i64 } else { dim };
                        if offset {
                            ee += bb;
                        }
                        bb = fix(bb);
                        ee = fix(ee);
                        if bm >> d & 1 == 1 {
                            bb = if s[d] > 0 { 0 } else { dim - 1 };
                        }
                        if em >> d & 1 == 1 {
                            ee = if s[d] > 0 { dim } else { -1 };
                        }
                        if sm >> d & 1 == 1 {
                            ee = bb + 1;
                            s[d] = 1;
                            shrink[d] = true;
                        }
                        b[d] = if s[d] > 0 {
                            bb.clamp(0, dim)
                        } else {
                            bb.clamp(-1, dim - 1)
                        };
                        e[d] = if s[d] > 0 {
                            ee.clamp(0, dim)
                        } else {
                            ee.clamp(-1, dim - 1)
                        };
                    }
                }
                let ranges: Vec<Vec<usize>> = (0..rank)
                    .map(|d| {
                        let mut v = Vec::new();
                        let mut i = b[d];
                        while (s[d] > 0 && i < e[d]) || (s[d] < 0 && i > e[d]) {
                            v.push(i as usize);
                            i += s[d];
                        }
                        v
                    })
                    .collect();
                let st = strides(&a.shape);
                let full: Vec<usize> = ranges.iter().map(|r| r.len()).collect();
                let n: usize = full.iter().product();
                let mut idx = Vec::with_capacity(n);
                let mut coord = vec![0usize; rank];
                for _ in 0..n {
                    idx.push((0..rank).map(|d| ranges[d][coord[d]] * st[d]).sum());
                    for d in (0..rank).rev() {
                        coord[d] += 1;
                        if coord[d] < full[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                let shape = full
                    .iter()
                    .enumerate()
                    .filter(|(d, _)| !shrink[*d])
                    .map(|(_, &x)| x)
                    .collect();
                one(a.gather_flat(&idx, shape))
            }
            // GATHER, EMBEDDING_LOOKUP
            36 | 7 => {
                let (params, ids) = if op.code == 7 {
                    (inp(1)?, inp(0)?)
                } else {
                    (inp(0)?, inp(1)?)
                };
                let axis = if op.code == 7 {
                    0
                } else {
                    norm_axis(o_i32(4, 0), params.shape.len())
                };
                ensure!(
                    op.code == 7 || o_i32(6, 0) == 0,
                    "gather batch_dims not supported"
                );
                let ids = ids.as_i32()?.to_vec();
                let id_shape = inp(if op.code == 7 { 0 } else { 1 })?.shape.clone();
                let outer: usize = params.shape[..axis].iter().product();
                let inner: usize = params.shape[axis + 1..].iter().product();
                let dim = params.shape[axis];
                let mut idx = Vec::with_capacity(outer * ids.len() * inner);
                for o in 0..outer {
                    for &i in &ids {
                        let i = if i < 0 { i + dim as i32 } else { i } as usize;
                        ensure!(i < dim, "gather index {i} out of range {dim}");
                        idx.extend((0..inner).map(|k| (o * dim + i) * inner + k));
                    }
                }
                let mut shape = params.shape[..axis].to_vec();
                shape.extend(&id_shape);
                shape.extend(&params.shape[axis + 1..]);
                one(params.gather_flat(&idx, shape))
            }
            // PAD
            34 => {
                let a = inp(0)?;
                let p = inp(1)?.as_i32()?;
                let rank = a.shape.len();
                let shape: Vec<usize> = (0..rank)
                    .map(|d| a.shape[d] + p[2 * d] as usize + p[2 * d + 1] as usize)
                    .collect();
                let st = strides(&a.shape);
                let n: usize = shape.iter().product();
                let src = a.as_f32()?;
                let mut v = vec![0.0f32; n];
                let mut coord = vec![0usize; rank];
                for out in v.iter_mut() {
                    let mut f = 0;
                    let mut inside = true;
                    for d in 0..rank {
                        let c = coord[d] as i64 - p[2 * d] as i64;
                        if c < 0 || c >= a.shape[d] as i64 {
                            inside = false;
                            break;
                        }
                        f += c as usize * st[d];
                    }
                    if inside {
                        *out = src[f];
                    }
                    for d in (0..rank).rev() {
                        coord[d] += 1;
                        if coord[d] < shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                one(Tensor::f32(shape, v))
            }
            // ONE_HOT
            85 => {
                let ids = inp(0)?;
                let depth = inp(1)?.as_i32()?[0] as usize;
                let (on, off) = (inp(2)?.as_f32()?[0], inp(3)?.as_f32()?[0]);
                ensure!(
                    o_i32(4, -1) == -1 || o_i32(4, -1) as usize == ids.shape.len(),
                    "one_hot axis"
                );
                let mut v = vec![off; ids.numel() * depth];
                for (i, &k) in ids.as_i32()?.iter().enumerate() {
                    if k >= 0 && (k as usize) < depth {
                        v[i * depth + k as usize] = on;
                    }
                }
                let mut shape = ids.shape.clone();
                shape.push(depth);
                one(Tensor::f32(shape, v))
            }
            // ARG_MAX, ARG_MIN
            56 | 79 => {
                let a = inp(0)?;
                let rank = a.shape.len();
                let axis = norm_axis(inp(1)?.as_i32()?[0], rank);
                let v = a.as_f32()?;
                let outer: usize = a.shape[..axis].iter().product();
                let inner: usize = a.shape[axis + 1..].iter().product();
                let dim = a.shape[axis];
                let mut out = Vec::with_capacity(outer * inner);
                for o in 0..outer {
                    for i in 0..inner {
                        let mut best = 0;
                        for k in 1..dim {
                            let x = v[(o * dim + k) * inner + i];
                            let y = v[(o * dim + best) * inner + i];
                            if (op.code == 56 && x > y) || (op.code == 79 && x < y) {
                                best = k;
                            }
                        }
                        out.push(best as i32);
                    }
                }
                let mut shape = a.shape.clone();
                shape.remove(axis);
                one(Tensor::i32(shape, out))
            }
            // CUMSUM
            128 => {
                let a = inp(0)?;
                let rank = a.shape.len();
                let axis = norm_axis(inp(1)?.as_i32()?[0], rank);
                let (excl, rev) = (
                    opt.is_some_and(|t| t.bool(4)),
                    opt.is_some_and(|t| t.bool(6)),
                );
                let outer: usize = a.shape[..axis].iter().product();
                let inner: usize = a.shape[axis + 1..].iter().product();
                let dim = a.shape[axis];
                let run = |get: &dyn Fn(usize) -> f64| -> Vec<f64> {
                    let mut out = vec![0.0; a.numel()];
                    for o in 0..outer {
                        for i in 0..inner {
                            let mut acc = 0.0;
                            for step in 0..dim {
                                let k = if rev { dim - 1 - step } else { step };
                                let f = (o * dim + k) * inner + i;
                                if excl {
                                    out[f] = acc;
                                    acc += get(f);
                                } else {
                                    acc += get(f);
                                    out[f] = acc;
                                }
                            }
                        }
                    }
                    out
                };
                match &a.data {
                    Data::F32(v) => {
                        let r = run(&|f| v[f] as f64);
                        one(Tensor::f32(
                            a.shape.clone(),
                            r.iter().map(|&x| x as f32).collect(),
                        ))
                    }
                    Data::I32(v) => {
                        let r = run(&|f| v[f] as f64);
                        one(Tensor::i32(
                            a.shape.clone(),
                            r.iter().map(|&x| x as i32).collect(),
                        ))
                    }
                    d => bail!("cumsum on {}", kind(d)),
                }
            }
            // RFFT2D (only an inner fft length of 1 on the second-to-last axis)
            131 => {
                let a = inp(0)?;
                let fl = inp(1)?.as_i32()?;
                ensure!(fl[0] == 1, "rfft2d with fft_length {fl:?} not supported");
                let w = fl[1] as usize;
                let rank = a.shape.len();
                ensure!(a.shape[rank - 2] == 1, "rfft2d over a non-unit axis");
                let iw = a.shape[rank - 1];
                let rows = a.numel() / iw;
                let bins = w / 2 + 1;
                let v = a.as_f32()?;
                let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(w);
                let mut out = vec![0.0f32; rows * bins * 2];
                for r in 0..rows {
                    let mut buf: Vec<rustfft::num_complex::Complex<f64>> = (0..w)
                        .map(|i| {
                            rustfft::num_complex::Complex::new(
                                if i < iw { v[r * iw + i] as f64 } else { 0.0 },
                                0.0,
                            )
                        })
                        .collect();
                    fft.process(&mut buf);
                    for k in 0..bins {
                        out[(r * bins + k) * 2] = buf[k].re as f32;
                        out[(r * bins + k) * 2 + 1] = buf[k].im as f32;
                    }
                }
                let mut shape = a.shape.clone();
                shape[rank - 1] = bins;
                one(Tensor {
                    shape,
                    data: Data::C64(out),
                })
            }
            // COMPLEX_ABS
            135 => {
                let a = inp(0)?;
                let Data::C64(v) = &a.data else {
                    bail!("complex_abs on {}", kind(&a.data))
                };
                one(Tensor::f32(
                    a.shape.clone(),
                    v.chunks(2)
                        .map(|c| ((c[0] as f64).hypot(c[1] as f64)) as f32)
                        .collect(),
                ))
            }
            // WHILE
            119 => {
                let (cond, body) = (o_i32(4, 0) as usize, o_i32(6, 0) as usize);
                let mut state: Vec<Tensor<'a>> = ins
                    .into_iter()
                    .map(|t| t.ok_or_else(|| anyhow!("while: missing input")))
                    .collect::<Result<_>>()?;
                loop {
                    let c = self.run_subgraph(cond, state.clone())?;
                    if !c[0].as_bool()?[0] {
                        break;
                    }
                    state = self
                        .run_subgraph(body, state)?
                        .into_iter()
                        .map(|t| t.to_owned_static())
                        .collect();
                }
                Ok(state)
            }
            c => bail!("TFLite builtin op {c} is not supported"),
        }
    }
}
