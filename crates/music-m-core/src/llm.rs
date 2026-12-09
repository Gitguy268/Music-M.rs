//! The Magenta RT 3 encoder–decoder transformer on the CPU, in f32.
//!
//! This is the reference path: it follows the upstream MLX code step by step
//! (`magenta_rt/mlx/depthformer.py`, `transformer.py` and the attention layers
//! of google/sequence-layers) and is checked against MLX outputs in tests.

use crate::config::{self, DEPTH, Dims, ENCODER, OUT_RVQ, TEMPORAL};
use crate::ops::{self, Mat};
use crate::store::Store;
use anyhow::{Result, ensure};
use std::borrow::Cow;
use std::collections::VecDeque;

/// Name prefix of the transformer in Google's checkpoint.
pub const CKPT_PREFIX: &str = "params/depthformer/";

fn get<'a>(s: &'a Store, prefix: &str, name: &str) -> Result<Cow<'a, [f32]>> {
    s.f32(&format!("{prefix}{name}"))
}

/// Holds the weights of one attention sublayer.
struct Attention<'a> {
    pre_norm: Cow<'a, [f32]>,
    post_norm: Cow<'a, [f32]>,
    q: Cow<'a, [f32]>,
    k: Cow<'a, [f32]>,
    v: Cow<'a, [f32]>,
    o: Cow<'a, [f32]>,
    sinks: Option<Cow<'a, [f32]>>,
}

impl<'a> Attention<'a> {
    fn load(s: &'a Store, p: &str, sinks: bool) -> Result<Self> {
        Ok(Self {
            pre_norm: get(s, p, "pre_norm/scale")?,
            post_norm: get(s, p, "post_norm/scale")?,
            q: get(s, p, "attention/query_projection/kernel")?,
            k: get(s, p, "attention/key_projection/kernel")?,
            v: get(s, p, "attention/value_projection/kernel")?,
            o: get(s, p, "output_projection/kernel")?,
            sinks: if sinks {
                Some(get(s, p, "attention/sink_scalars")?)
            } else {
                None
            },
        })
    }
}

struct Ffn<'a> {
    pre_norm: Cow<'a, [f32]>,
    post_norm: Cow<'a, [f32]>,
    w1: Cow<'a, [f32]>,
    b1: Cow<'a, [f32]>,
    w2: Cow<'a, [f32]>,
    b2: Cow<'a, [f32]>,
}

impl<'a> Ffn<'a> {
    fn load(s: &'a Store, p: &str) -> Result<Self> {
        Ok(Self {
            pre_norm: get(s, p, "pre_norm/scale")?,
            post_norm: get(s, p, "post_norm/scale")?,
            w1: get(s, p, "ffn_layer1/kernel")?,
            b1: get(s, p, "ffn_layer1/bias")?,
            w2: get(s, p, "ffn_layer2/kernel")?,
            b2: get(s, p, "ffn_layer2/bias")?,
        })
    }

    fn forward(&self, x: &mut [f32], d: &Dims, trace: &mut dyn FnMut(&str, &[f32])) {
        let h = ops::rms_norm(x, &self.pre_norm, config::NORM_EPS);
        trace("in:ff.w1", &h);
        let mut a = Mat::InOut {
            w: &self.w1,
            inp: d.model,
            out: d.hidden,
        }
        .apply(&h, Some(&self.b1));
        for v in a.iter_mut() {
            *v = ops::gelu_tanh(*v);
        }
        trace("in:ff.w2", &a);
        let y = Mat::InOut {
            w: &self.w2,
            inp: d.hidden,
            out: d.model,
        }
        .apply(&a, Some(&self.b2));
        let y = ops::rms_norm(&y, &self.post_norm, config::NORM_EPS);
        ops::add_in_place(x, &y);
    }
}

/// Keys and values of the past frames one attention layer can still see.
#[derive(Clone, Default)]
pub struct KvCache {
    /// Oldest first; at most `past` entries.
    entries: VecDeque<(Vec<f32>, Vec<f32>)>,
    /// Frames seen so far: the RoPE position of the next frame.
    pub time: usize,
}

/// How one attention sublayer weighs its window.
#[derive(Clone, Copy)]
struct AttendCfg {
    dims: Dims,
    /// Distance-aware dropout in its inference form (temporal self-attention).
    dad: bool,
}

impl<'a> Attention<'a> {
    /// Projects queries from `x_norm` and keys/values from `kv_src`, attends
    /// over the cache plus the current entry, and returns the residual input.
    fn attend(
        &self,
        x_norm: &[f32],
        kv_src: &[f32],
        cache: &mut KvCache,
        cfg: AttendCfg,
        trace: &mut dyn FnMut(&str, &[f32]),
    ) -> Vec<f32> {
        let d = cfg.dims;
        let width = d.heads * d.head_dim;
        let mut q = Mat::InOut {
            w: &self.q,
            inp: d.model,
            out: width,
        }
        .apply(x_norm, None);
        let mut k = Mat::InOut {
            w: &self.k,
            inp: d.model,
            out: width,
        }
        .apply(kv_src, None);
        let v = Mat::InOut {
            w: &self.v,
            inp: d.model,
            out: width,
        }
        .apply(kv_src, None);
        let pos = cache.time as f32;
        for h in 0..d.heads {
            ops::rope(
                &mut q[h * d.head_dim..(h + 1) * d.head_dim],
                pos,
                config::ROPE_BASE,
            );
            ops::rope(
                &mut k[h * d.head_dim..(h + 1) * d.head_dim],
                pos,
                config::ROPE_BASE,
            );
        }
        let scale = 1.0 / (d.head_dim as f32).sqrt();
        for x in q.iter_mut() {
            *x *= scale;
        }

        // Window: cached past frames (oldest first), then the current one.
        let n_past = cache.entries.len();
        let mut ctx = vec![0.0f32; width];
        let sink = self.sinks.is_some() as usize;
        // Position of the current key counted from the window start, as
        // upstream: buffer slots are `past` wide even when not yet filled.
        let k_dim = d.past + 1 + sink;
        for h in 0..d.heads {
            let r = h * d.head_dim..(h + 1) * d.head_dim;
            let qh = &q[r.clone()];
            // logits: [sink?] + past + current
            let mut logits = Vec::with_capacity(n_past + 1 + sink);
            if let Some(s) = &self.sinks {
                logits.push(s[h]);
            }
            for (kk, _) in cache.entries.iter() {
                logits.push(ops::dot(qh, &kk[r.clone()]));
            }
            logits.push(ops::dot(qh, &k[r.clone()]));
            ops::softmax_in_place(&mut logits);
            if cfg.dad {
                // Distance from the query: 0 for the current key, n for the
                // n-th previous frame; the sink sits at the window start.
                let keep = |dist: usize| {
                    1.0 - (config::DAD_RATE - config::DAD_ALPHA.powi(dist as i32)).max(0.0)
                };
                let total = logits.len();
                for (i, w) in logits.iter_mut().enumerate() {
                    let dist = if sink == 1 && i == 0 {
                        k_dim - 1
                    } else {
                        total - 1 - i
                    };
                    *w *= keep(dist);
                }
            }
            let out = &mut ctx[r.clone()];
            let weights = &logits[sink..];
            for (w, (_, vv)) in weights.iter().zip(cache.entries.iter()) {
                for (o, x) in out.iter_mut().zip(&vv[r.clone()]) {
                    *o += w * x;
                }
            }
            let w = weights[n_past];
            for (o, x) in out.iter_mut().zip(&v[r.clone()]) {
                *o += w * x;
            }
        }
        cache.entries.push_back((k, v));
        if cache.entries.len() > d.past {
            cache.entries.pop_front();
        }
        cache.time += 1;
        trace("in:o", &ctx);
        // Output projection kernel is [d, n, h]: [out, in].
        Mat::OutIn {
            w: &self.o,
            inp: width,
            out: d.model,
        }
        .apply(&ctx, None)
    }

    /// Residual self- (or cross-) attention sublayer.
    fn forward(
        &self,
        x: &mut [f32],
        source: Option<&[f32]>,
        cache: &mut KvCache,
        cfg: AttendCfg,
        trace: &mut dyn FnMut(&str, &[f32]),
    ) {
        let h = ops::rms_norm(x, &self.pre_norm, config::NORM_EPS);
        match source {
            None => trace("in:qkv", &h),
            Some(src) => {
                trace("in:q", &h);
                trace("in:kv", src);
            }
        }
        let y = self.attend(&h, source.unwrap_or(&h), cache, cfg, trace);
        let y = ops::rms_norm(&y, &self.post_norm, config::NORM_EPS);
        ops::add_in_place(x, &y);
    }
}

struct Block<'a> {
    self_attn: Attention<'a>,
    cross_attn: Option<Attention<'a>>,
    ffn: Ffn<'a>,
}

impl<'a> Block<'a> {
    fn load(s: &'a Store, p: &str, sinks: bool, cross: bool) -> Result<Self> {
        Ok(Self {
            self_attn: Attention::load(s, &format!("{p}self_attention/"), sinks)?,
            cross_attn: if cross {
                Some(Attention::load(s, &format!("{p}cross_attention/"), sinks)?)
            } else {
                None
            },
            ffn: Ffn::load(s, &format!("{p}ffn/"))?,
        })
    }
}

/// Per-layer caches of one transformer stack.
#[derive(Clone, Default)]
pub struct StackState {
    pub self_kv: Vec<KvCache>,
    pub cross_kv: Vec<KvCache>,
}

impl StackState {
    fn new(layers: usize) -> Self {
        Self {
            self_kv: vec![KvCache::default(); layers],
            cross_kv: vec![KvCache::default(); layers],
        }
    }
}

struct Stack<'a> {
    blocks: Vec<Block<'a>>,
    dims: Dims,
    dad: bool,
}

impl<'a> Stack<'a> {
    fn load(
        s: &'a Store,
        p: &str,
        dims: Dims,
        sinks: bool,
        cross: bool,
        dad: bool,
    ) -> Result<Self> {
        let blocks = (0..dims.layers)
            .map(|i| Block::load(s, &format!("{p}x_layers_{i}/"), sinks, cross))
            .collect::<Result<_>>()?;
        Ok(Self { blocks, dims, dad })
    }

    fn forward(
        &self,
        x: &mut [f32],
        source: Option<&[f32]>,
        st: &mut StackState,
        mut trace: impl FnMut(&str, &[f32]),
    ) {
        for (i, b) in self.blocks.iter().enumerate() {
            b.self_attn.forward(
                x,
                None,
                &mut st.self_kv[i],
                AttendCfg {
                    dims: self.dims,
                    dad: self.dad,
                },
                &mut |n, v| trace(&n.replace("in:", &format!("in:{i}.sa.")), v),
            );
            trace(&format!("block{i}_sub0"), x);
            if let Some(c) = &b.cross_attn {
                c.forward(
                    x,
                    source,
                    &mut st.cross_kv[i],
                    AttendCfg {
                        dims: self.dims,
                        dad: false,
                    },
                    &mut |n, v| trace(&n.replace("in:", &format!("in:{i}.ca.")), v),
                );
                trace(&format!("block{i}_sub1"), x);
            }
            b.ffn.forward(x, &self.dims, &mut |n, v| {
                trace(&n.replace("in:ff", &format!("in:{i}.ff")), v)
            });
            trace(&format!("block{i}"), x);
        }
    }
}

/// Streaming state of one generation.
#[derive(Clone)]
pub struct State {
    pub encoder: StackState,
    pub temporal: StackState,
    /// Tokens (full vocabulary ids) of the previous output frame.
    pub previous: [i32; OUT_RVQ],
    pub frames: usize,
}

/// The transformer, borrowing its weights from a [`Store`].
pub struct Llm<'a> {
    style_embed: Cow<'a, [f32]>,
    style_adapter: Cow<'a, [f32]>,
    regular_embed: Cow<'a, [f32]>,
    encoder: Stack<'a>,
    encoder_ln: (Cow<'a, [f32]>, Cow<'a, [f32]>),
    embed: Cow<'a, [f32]>,
    temporal: Stack<'a>,
    depth_adapter: Cow<'a, [f32]>,
    depth: Stack<'a>,
    final_ln: (Cow<'a, [f32]>, Cow<'a, [f32]>),
    to_logits: Cow<'a, [f32]>,
    to_logits_bias: Cow<'a, [f32]>,
}

/// Picks one token from a window of logits; see [`crate::sample`].
pub trait Pick {
    /// `logits` are the soft-capped logits of codebook `rvq`
    /// (vocabulary ids `[lo, lo + 1024)`); returns an index into them.
    fn pick(&mut self, rvq: usize, logits: &[f32]) -> usize;
}

impl<'a> Llm<'a> {
    /// Loads from a store whose names carry `prefix` (Google's checkpoint uses [`CKPT_PREFIX`]).
    pub fn load(s: &'a Store, prefix: &str) -> Result<Self> {
        let e = format!("{prefix}encoder/body/");
        let d = format!("{prefix}decoder/");
        let llm = Self {
            style_embed: s.f32(&format!(
                "{e}layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding"
            ))?,
            style_adapter: s.f32(&format!(
                "{e}layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel"
            ))?,
            regular_embed: s.f32(&format!(
                "{e}layers_1/branched_regular_embedder/regular_embedder/embedding"
            ))?,
            encoder: Stack::load(s, &format!("{e}transformer/"), ENCODER, true, false, false)?,
            encoder_ln: (
                s.f32(&format!("{e}encoder_ln/scale"))?,
                s.f32(&format!("{e}encoder_ln/bias"))?,
            ),
            embed: s.f32(&format!("{d}decoder_embedding/embedding/embedding"))?,
            temporal: Stack::load(
                s,
                &format!("{d}temporal_body/transformer/"),
                TEMPORAL,
                true,
                true,
                true,
            )?,
            depth_adapter: s.f32(&format!("{d}depth_body/depth_input_adapter/kernel"))?,
            depth: Stack::load(
                s,
                &format!("{d}depth_body/transformer/"),
                DEPTH,
                false,
                false,
                false,
            )?,
            final_ln: (
                s.f32(&format!("{d}depth_body/final_ln/scale"))?,
                s.f32(&format!("{d}depth_body/final_ln/bias"))?,
            ),
            to_logits: s.f32(&format!("{d}depth_body/to_logits/kernel"))?,
            to_logits_bias: s.f32(&format!("{d}depth_body/to_logits/bias"))?,
        };
        ensure!(
            llm.embed.len() == config::VOCAB * TEMPORAL.model,
            "unexpected decoder embedding size"
        );
        Ok(llm)
    }

    pub fn initial_state(&self) -> State {
        State {
            encoder: StackState::new(ENCODER.layers),
            temporal: StackState::new(TEMPORAL.layers),
            previous: [0; OUT_RVQ],
            frames: 0,
        }
    }

    /// Encoder input embedding of one conditioning frame.
    pub fn embed_conditioning(&self, cond: &[i32; config::COND_CHANNELS]) -> Vec<f32> {
        let m = ENCODER.model;
        // Style branch: sum of 12 level embeddings, then a dense 768 -> 3072.
        let mut style = vec![0.0f32; config::STYLE_EMBED];
        for r in 0..config::STYLE_RVQ {
            let row = cond[r] as usize + r * config::STYLE_ROWS_PER_LEVEL;
            ops::add_in_place(
                &mut style,
                &self.style_embed[row * config::STYLE_EMBED..(row + 1) * config::STYLE_EMBED],
            );
        }
        let style = Mat::InOut {
            w: &self.style_adapter,
            inp: config::STYLE_EMBED,
            out: m,
        }
        .apply(&style, None);
        // Regular branch: mean of per-channel embeddings.
        let mut regular = vec![0.0f32; m];
        let mut offset = 0usize;
        for (c, rows) in config::REGULAR_ROWS.iter().enumerate() {
            let row = offset + cond[config::STYLE_RVQ + c] as usize;
            ops::add_in_place(&mut regular, &self.regular_embed[row * m..(row + 1) * m]);
            offset += rows;
        }
        let n = config::REGULAR_ROWS.len() as f32;
        // The two branches are averaged.
        style
            .iter()
            .zip(&regular)
            .map(|(a, b)| 0.5 * (a + b / n))
            .collect()
    }

    /// Runs the encoder on one frame; returns its output (the cross-attention source).
    pub fn encode(
        &self,
        cond: &[i32; config::COND_CHANNELS],
        st: &mut State,
        mut trace: impl FnMut(&str, &[f32]),
    ) -> Vec<f32> {
        let mut x = self.embed_conditioning(cond);
        trace("enc_embed", &x);
        self.encoder.forward(&mut x, None, &mut st.encoder, |n, v| {
            trace(&format!("enc_{n}"), v)
        });
        let y = ops::layer_norm(&x, &self.encoder_ln.0, &self.encoder_ln.1, config::NORM_EPS);
        trace("enc_out", &y);
        y
    }

    fn embed_token(&self, token: i32) -> Vec<f32> {
        let m = TEMPORAL.model;
        let s = (m as f32).sqrt();
        let t = token as usize;
        self.embed[t * m..(t + 1) * m]
            .iter()
            .map(|v| v * s)
            .collect()
    }

    /// One frame: conditioning tokens in, 12 output tokens (full-vocabulary ids) out.
    pub fn step(
        &self,
        cond: &[i32; config::COND_CHANNELS],
        st: &mut State,
        pick: &mut dyn Pick,
        mut trace: impl FnMut(&str, &[f32]),
    ) -> [i32; OUT_RVQ] {
        let source = self.encode(cond, st, &mut trace);

        // Temporal input: mean of the previous frame's token embeddings.
        let m = TEMPORAL.model;
        let mut x = vec![0.0f32; m];
        for t in st.previous {
            ops::add_in_place(&mut x, &self.embed_token(t));
        }
        for v in x.iter_mut() {
            *v /= OUT_RVQ as f32;
        }
        trace("temporal_in", &x);
        self.temporal
            .forward(&mut x, Some(&source), &mut st.temporal, |n, v| {
                trace(&format!("tmp_{n}"), v)
            });
        trace("temporal_out", &x);

        let tokens = self.depth_frame(&x, pick, &mut trace);
        st.previous = tokens;
        st.frames += 1;
        tokens
    }

    /// The depth decoder: 12 RVQ tokens from one temporal output.
    pub fn depth_frame(
        &self,
        temporal_out: &[f32],
        pick: &mut dyn Pick,
        mut trace: impl FnMut(&str, &[f32]),
    ) -> [i32; OUT_RVQ] {
        let mut st = StackState::new(DEPTH.layers);
        let mut input = temporal_out.to_vec();
        let mut tokens = [0i32; OUT_RVQ];
        let adapter = Mat::InOut {
            w: &self.depth_adapter,
            inp: TEMPORAL.model,
            out: DEPTH.model,
        };
        let logits_mat = Mat::InOut {
            w: &self.to_logits,
            inp: DEPTH.model,
            out: config::VOCAB,
        };
        for r in 0..OUT_RVQ {
            trace("dep_in:adapter", &input);
            let mut h = adapter.apply(&input, None);
            self.depth.forward(&mut h, None, &mut st, |n, v| {
                if n.starts_with("in:") {
                    trace(&format!("dep_{n}"), v)
                }
            });
            let h = ops::layer_norm(&h, &self.final_ln.0, &self.final_ln.1, config::NORM_EPS);
            trace("dep_in:logits", &h);
            let lo = config::NUM_RESERVED_TOKENS + r * config::CODEBOOK_SIZE;
            let mut logits = logits_mat.apply_rows(
                &h,
                lo,
                lo + config::CODEBOOK_SIZE,
                Some(&self.to_logits_bias),
            );
            for v in logits.iter_mut() {
                *v = (*v / config::SOFT_CAP_LOGITS).tanh() * config::SOFT_CAP_LOGITS;
            }
            trace(&format!("logits{r}"), &logits);
            let idx = pick.pick(r, &logits);
            tokens[r] = (lo + idx) as i32;
            input = self.embed_token(tokens[r]);
        }
        tokens
    }
}
