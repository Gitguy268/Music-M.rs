//! Small f32 building blocks for the CPU path.

/// A dense weight matrix in one of two layouts.
#[derive(Clone, Copy)]
pub enum Mat<'a> {
    /// `w[i * out + o]`: JAX `Dense` kernels, `[in, out]`.
    InOut {
        w: &'a [f32],
        inp: usize,
        out: usize,
    },
    /// `w[o * inp + i]`: einsum kernels like `dnh`, `[out, in]`.
    OutIn {
        w: &'a [f32],
        inp: usize,
        out: usize,
    },
}

impl Mat<'_> {
    pub fn out(&self) -> usize {
        match self {
            Mat::InOut { out, .. } | Mat::OutIn { out, .. } => *out,
        }
    }

    /// `y = x · W` (+ `bias`).
    pub fn apply(&self, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        let mut y = vec![0.0f32; self.out()];
        self.apply_into(x, &mut y);
        if let Some(b) = bias {
            for (v, b) in y.iter_mut().zip(b) {
                *v += b;
            }
        }
        y
    }

    /// Output rows `[lo, hi)` only.
    pub fn apply_rows(&self, x: &[f32], lo: usize, hi: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let mut y = vec![0.0f32; hi - lo];
        match *self {
            Mat::InOut { w, inp, out } => {
                assert_eq!(x.len(), inp);
                par_chunks(&mut y, 256, |start, chunk| {
                    for (i, xi) in x.iter().enumerate() {
                        let row = &w[i * out + lo + start..i * out + lo + start + chunk.len()];
                        for (c, r) in chunk.iter_mut().zip(row) {
                            *c += xi * r;
                        }
                    }
                });
            }
            Mat::OutIn { w, inp, .. } => {
                par_chunks(&mut y, 64, |start, chunk| {
                    for (j, c) in chunk.iter_mut().enumerate() {
                        let o = lo + start + j;
                        *c = dot(&w[o * inp..(o + 1) * inp], x);
                    }
                });
            }
        }
        if let Some(b) = bias {
            for (v, b) in y.iter_mut().zip(&b[lo..hi]) {
                *v += b;
            }
        }
        y
    }

    fn apply_into(&self, x: &[f32], y: &mut [f32]) {
        match *self {
            Mat::InOut { w, inp, out } => {
                assert_eq!(x.len(), inp);
                par_chunks(y, 256, |start, chunk| {
                    for (i, xi) in x.iter().enumerate() {
                        let row = &w[i * out + start..i * out + start + chunk.len()];
                        for (c, r) in chunk.iter_mut().zip(row) {
                            *c += xi * r;
                        }
                    }
                });
            }
            Mat::OutIn { w, inp, .. } => {
                assert_eq!(x.len(), inp);
                par_chunks(y, 64, |start, chunk| {
                    for (j, c) in chunk.iter_mut().enumerate() {
                        let o = start + j;
                        *c = dot(&w[o * inp..(o + 1) * inp], x);
                    }
                });
            }
        }
    }
}

/// Runs `f(start, chunk)` over chunks of `y`, in parallel where threads exist.
pub fn par_chunks(y: &mut [f32], size: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        y.par_chunks_mut(size)
            .enumerate()
            .for_each(|(i, c)| f(i * size, c));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (i, c) in y.chunks_mut(size).enumerate() {
            f(i * size, c);
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight accumulators keep the loop vectorizable.
    let mut acc = [0.0f32; 8];
    let chunks = a.len() / 8;
    for c in 0..chunks {
        for k in 0..8 {
            acc[k] += a[c * 8 + k] * b[c * 8 + k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        s += a[i] * b[i];
    }
    s
}

pub fn rms_norm(x: &[f32], scale: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter().zip(scale).map(|(v, s)| v * r * s).collect()
}

pub fn layer_norm(x: &[f32], scale: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let r = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(scale)
        .zip(bias)
        .map(|((v, s), b)| (v - mean) * r * s + b)
        .collect()
}

/// GELU, tanh approximation (`nn.gelu_approx`).
pub fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2/pi)
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

/// Rotary position encoding on one head vector, half-split pairing.
pub fn rope(v: &mut [f32], position: f32, base: f32) {
    let half = v.len() / 2;
    for i in 0..half {
        let exponent = 2.0 * i as f32 / v.len() as f32;
        let timescale = base.powf(exponent);
        let r = position / timescale;
        let (s, c) = r.sin_cos();
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

pub fn softmax_in_place(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

pub fn add_in_place(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
