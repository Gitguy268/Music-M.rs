# Progress

Working notes for the Music-M.rs build. Newest first.

## 2026-12-09

- Transformer (encoder, temporal and depth decoder) runs on the CPU in f32 and
  matches Google's MLX model in f32: worst logit difference 1.5e-4 over 25
  frames × 12 codebooks (gate 1e-3). With MLX's Threefry random stream ported,
  all 300 sampled tokens are identical to the MLX run (seed 42, top-k 30,
  temperature 1.0).
- Golden data: `tools/golden.py` (upstream MLX package, fp32), saved in
  `.cache/golden` (not in git).
- GPU engine choice: plain wgpu + WGSL kernels instead of burn. The model at
  batch 1 needs a small fixed set of ops (matvec, norms, RoPE, windowed
  attention, embedding gathers, convolutions for the codec), and owning every
  dispatch keeps the per-frame command count low, which matters most in the
  browser. burn 0.22's quantized matmul path was not needed.
- Facts: the exported upstream model runs at batch 1; the CFG scales are
  conditioning tokens, not extra passes. Temporal self-attention applies
  distance-aware weighting `1 - max(0, 0.999 - 0.9^d)` at inference.
