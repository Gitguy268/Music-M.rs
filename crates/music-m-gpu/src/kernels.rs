//! WGSL kernels. Weight formats: 0 = q4, 1 = q8, 2 = f16 (see docs/FORMAT.md).

/// `y[r] = W[row_off + r] · x` (+ bias, gelu, soft cap), 16 rows per workgroup.
pub const MATVEC: &str = r#"
const FMT: u32 = __FMT__u;
const TPR: u32 = 16u;
const RPW: u32 = 16u;
struct P { rows: u32, cols: u32, row_off: u32, flags: u32, out_off: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> s: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> part: array<f32, 256>;
fn scale(b: u32) -> f32 { return unpack2x16float(s[b >> 1u])[b & 1u]; }
fn tanh_safe(v: f32) -> f32 { return tanh(clamp(v, -20.0, 20.0)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let lane = li % TPR;
  let r = (wg.x + wg.y * 65535u) * RPW + li / TPR;
  let row = r + p.row_off;
  let nb = p.cols / 32u;
  var acc = 0.0;
  if (r < p.rows) {
    for (var b = lane; b < nb; b += TPR) {
      let blk = row * nb + b;
      let xv = b * 8u;
      var sum = 0.0;
      if (FMT == 0u) {
        for (var k = 0u; k < 4u; k++) {
          let word = w[blk * 4u + k];
          let lo = unpack4x8unorm(word & 0x0f0f0f0fu) * 255.0 - 8.0;
          let hi = unpack4x8unorm((word >> 4u) & 0x0f0f0f0fu) * 255.0 - 8.0;
          sum += dot(lo, x[xv + 2u * k]) + dot(hi, x[xv + 2u * k + 1u]);
        }
        acc += sum * scale(blk);
      } else if (FMT == 1u) {
        for (var k = 0u; k < 8u; k++) {
          sum += dot(unpack4x8snorm(w[blk * 8u + k]), x[xv + k]);
        }
        acc += sum * scale(blk);
      } else {
        for (var k = 0u; k < 8u; k++) {
          let v = vec4<f32>(unpack2x16float(w[blk * 16u + 2u * k]), unpack2x16float(w[blk * 16u + 2u * k + 1u]));
          sum += dot(v, x[xv + k]);
        }
        acc += sum;
      }
    }
  }
  part[li] = acc;
  workgroupBarrier();
  for (var off = TPR / 2u; off > 0u; off >>= 1u) {
    if (lane < off) { part[li] += part[li + off]; }
    workgroupBarrier();
  }
  if (lane == 0u && r < p.rows) {
    var v = part[li];
    if ((p.flags & 1u) != 0u) { v += bias[row]; }
    if ((p.flags & 2u) != 0u) { v = 0.5 * v * (1.0 + tanh_safe(0.7978846 * (v + 0.044715 * v * v * v))); }
    if ((p.flags & 4u) != 0u) { v = tanh_safe(v / 30.0) * 30.0; }
    y[r + p.out_off] = v;
  }
}
"#;

/// RMS norm (mode 0: `y = norm(x)`; mode 1: `y += norm(x)`) or layer norm (mode 2).
pub const NORM: &str = r#"
struct P { n: u32, mode: u32, eps: f32, p3: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> sc: array<f32>;
@group(0) @binding(2) var<storage, read> bi: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> red: array<f32, 256>;
fn reduce(li: u32, v: f32) -> f32 {
  red[li] = v;
  workgroupBarrier();
  for (var off = 128u; off > 0u; off >>= 1u) {
    if (li < off) { red[li] += red[li + off]; }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let n = f32(p.n);
  var mean = 0.0;
  if (p.mode == 2u) {
    var s = 0.0;
    for (var i = li; i < p.n; i += 256u) { s += x[i]; }
    mean = reduce(li, s) / n;
  }
  var q = 0.0;
  for (var i = li; i < p.n; i += 256u) { let d = x[i] - mean; q += d * d; }
  let r = 1.0 / sqrt(reduce(li, q) / n + p.eps);
  for (var i = li; i < p.n; i += 256u) {
    let v = (x[i] - mean) * r * sc[i];
    if (p.mode == 0u) { y[i] = v; }
    else if (p.mode == 1u) { y[i] = y[i] + v; }
    else { y[i] = v + bi[i]; }
  }
}
"#;

/// Rotary encoding of q and k for one head per workgroup; stores k, v in the
/// ring cache at `pos % cap` and the scaled q in `qo`.
pub const ROPE_STORE: &str = r#"
struct P { hd: u32, width: u32, q_off: u32, kv_off: u32, cap: u32, row: u32, q_scale: f32, pos_static: u32 }
@group(0) @binding(0) var<storage, read> qs: array<f32>;
@group(0) @binding(1) var<storage, read> kv: array<f32>;
@group(0) @binding(2) var<storage, read_write> qo: array<f32>;
@group(0) @binding(3) var<storage, read_write> kc: array<f32>;
@group(0) @binding(4) var<storage, read_write> vc: array<f32>;
@group(0) @binding(5) var<storage, read> rope: array<f32>;
@group(0) @binding(6) var<storage, read> st: array<u32>;
@group(0) @binding(7) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let half = p.hd / 2u;
  if (i >= half) { return; }
  var pos = p.pos_static;
  if (pos == 0xffffffffu) { pos = st[0]; }
  let slot = pos % p.cap;
  let base = wg.x * p.hd;
  let c = rope[p.row * 128u + i];
  let s = rope[p.row * 128u + 64u + i];
  let qa = qs[p.q_off + base + i];
  let qb = qs[p.q_off + base + i + half];
  qo[base + i] = (qa * c - qb * s) * p.q_scale;
  qo[base + i + half] = (qb * c + qa * s) * p.q_scale;
  let ka = kv[p.kv_off + base + i];
  let kb = kv[p.kv_off + base + i + half];
  let o = slot * p.width + base;
  kc[o + i] = ka * c - kb * s;
  kc[o + i + half] = kb * c + ka * s;
  vc[o + i] = kv[p.kv_off + p.width + base + i];
  vc[o + i + half] = kv[p.kv_off + p.width + base + i + half];
}
"#;

/// One query against the ring cache (past frames + current), optional sink
/// logit and distance-aware weights; one head per workgroup.
pub const ATTEND: &str = r#"
struct P { hd: u32, width: u32, cap: u32, past: u32, flags: u32, pos_static: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<f32>;
@group(0) @binding(2) var<storage, read> vc: array<f32>;
@group(0) @binding(3) var<storage, read> sinks: array<f32>;
@group(0) @binding(4) var<storage, read_write> ctx: array<f32>;
@group(0) @binding(5) var<storage, read> st: array<u32>;
@group(0) @binding(6) var<storage, read> keep: array<f32>;
@group(0) @binding(7) var<uniform> p: P;
var<workgroup> qv: array<f32, 128>;
var<workgroup> lg: array<f32, 64>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  var pos = p.pos_static;
  if (pos == 0xffffffffu) { pos = st[0]; }
  let npast = min(pos, p.past);
  let nk = npast + 1u;
  let base = wg.x * p.hd;
  qv[li] = q[base + li];
  workgroupBarrier();
  if (li < nk) {
    let t = pos - npast + li;
    let o = (t % p.cap) * p.width + base;
    var d = 0.0;
    for (var j = 0u; j < p.hd; j++) { d += qv[j] * kc[o + j]; }
    lg[li] = d;
  }
  workgroupBarrier();
  if (li == 0u) {
    let sink = (p.flags & 1u) != 0u;
    var m = -3.0e38;
    if (sink) { m = sinks[wg.x]; }
    for (var j = 0u; j < nk; j++) { m = max(m, lg[j]); }
    var sum = 0.0;
    if (sink) { sum = exp(sinks[wg.x] - m); }
    for (var j = 0u; j < nk; j++) { let e = exp(lg[j] - m); lg[j] = e; sum += e; }
    for (var j = 0u; j < nk; j++) {
      var v = lg[j] / sum;
      if ((p.flags & 2u) != 0u) { v *= keep[npast - j]; }
      lg[j] = v;
    }
  }
  workgroupBarrier();
  var acc = 0.0;
  for (var j = 0u; j < nk; j++) {
    let t = pos - npast + j;
    acc += lg[j] * vc[(t % p.cap) * p.width + base + li];
  }
  ctx[base + li] = acc;
}
"#;

/// `out[c] = scale * Σ_j E[tok[off + j]][c]` over `n` tokens.
pub const GATHER: &str = r#"
const FMT: u32 = __FMT__u;
struct P { cols: u32, n: u32, tok_off: u32, scale: f32 }
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> s: array<u32>;
@group(0) @binding(2) var<storage, read> tok: array<i32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
fn scale(b: u32) -> f32 { return unpack2x16float(s[b >> 1u])[b & 1u]; }
fn deq(row: u32, c: u32) -> f32 {
  let e = row * p.cols + c;
  if (FMT == 0u) {
    let blk = e / 32u;
    let i = e % 32u;
    let word = w[blk * 4u + i / 8u];
    let j = i % 8u;
    let shift = select(8u * (j - 4u) + 4u, 8u * j, j < 4u);
    return (f32((word >> shift) & 15u) - 8.0) * scale(blk);
  } else if (FMT == 1u) {
    return unpack4x8snorm(w[e / 4u])[e % 4u] * scale(e / 32u);
  }
  return unpack2x16float(w[e / 2u])[e % 2u];
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let c = g.x;
  if (c >= p.cols) { return; }
  var acc = 0.0;
  for (var j = 0u; j < p.n; j++) { acc += deq(u32(tok[p.tok_off + j]), c); }
  o[c] = acc * p.scale;
}
"#;

/// Top-k + Gumbel sampling of one 1024-wide codebook window.
pub const SAMPLE: &str = r#"
struct P { r: u32, lo: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> noise: array<f32>;
@group(0) @binding(2) var<storage, read> forced: array<i32>;
@group(0) @binding(3) var<storage, read_write> tokens: array<i32>;
@group(0) @binding(4) var<storage, read_write> dbg: array<f32>;
@group(0) @binding(5) var<storage, read> samp: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
var<workgroup> sv: array<f32, 1024>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  for (var i = li; i < 1024u; i += 256u) {
    sv[i] = logits[i];
    dbg[p.r * 1024u + i] = logits[i];
  }
  workgroupBarrier();
  for (var k = 2u; k <= 1024u; k <<= 1u) {
    for (var j = k >> 1u; j > 0u; j >>= 1u) {
      for (var t = li; t < 512u; t += 256u) {
        let i = (t / j) * 2u * j + (t % j);
        let l = i + j;
        let desc = (i & k) == 0u;
        let a = sv[i];
        let b = sv[l];
        if ((a < b) == desc && a != b) { sv[i] = b; sv[l] = a; }
      }
      workgroupBarrier();
    }
  }
  let k = clamp(u32(samp[0]), 1u, 1024u);
  let temperature = samp[1];
  let kth = sv[k - 1u];
  var best = -3.4e38;
  var idx = 0u;
  for (var i = li * 4u; i < li * 4u + 4u; i++) {
    var l = logits[i];
    if (l < kth) { l = -0.7 * 3.4028235e38; }
    let v = l + noise[p.r * 1024u + i] * temperature;
    if (v > best) { best = v; idx = i; }
  }
  bv[li] = best;
  bi[li] = idx;
  workgroupBarrier();
  for (var off = 128u; off > 0u; off >>= 1u) {
    if (li < off) {
      let ov = bv[li + off];
      let oi = bi[li + off];
      if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; }
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let f = forced[p.r];
    tokens[p.r] = select(i32(p.lo + bi[0]), f, f >= 0);
  }
}
"#;
