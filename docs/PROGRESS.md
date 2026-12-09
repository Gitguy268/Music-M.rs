# Progress

Working notes for the Music-M.rs build. Newest first.

## 2026-12-09 (afternoon)

- Golden data now covers 80 frames, past the 50-frame attention window, so
  the window wrap, cross-attention buffer and DAD tail are tested. Results
  on the CPU (f32) against upstream MLX (f32):
  - transformer: worst logit difference 1.7e-4 over 80 frames x 12 codebooks
    (gate 1e-3); 960/960 sampled tokens identical;
  - SpectroStream decoder: 92.9 dB SNR (gate 40 dB);
  - SpectroStream encoder (streaming, uneven chunks): 972/972 tokens equal;
  - whole system (tokens to int16 audio): within 1 LSB over 307,200 samples;
  - MusicCoCa text (3 prompts) and audio: embeddings within 7e-7, style
    tokens equal; tokenizer equal to SentencePiece on 17 tricky prompts.
- MusicCoCa runs Google's `.tflite` files unchanged on a small TFLite
  interpreter written for this project (tract-tflite could not load any of
  the five graphs: EMBEDDING_LOOKUP, WHILE, ONE_HOT, GATHER missing).
- CPU speed: 25 frames in 12.8 s (RTF about 13); the codec alone is about
  170 ms a frame. MusicCoCa: 0.65 s per text prompt, 12.7 s per 10 s of audio.
- GPU spike on this Mac (Apple M4, 10 GPU cores, 16 GB, about 120 GB/s):
  matrix-vector kernels in WGSL through wgpu reach about 100 GB/s for q4,
  q8 and f16 once q4 nibbles are packed GPU-friendly (word k holds elements
  8k..8k+3 in its low nibbles and 8k+4..8k+7 in its high nibbles, one f16
  scale per 32). A frame reads about 3.1 billion weights, so the floor is
  about 17 ms (q4), 33 ms (q8) and 60 ms (f16) against the 40 ms frame:
  f16 cannot run live on this chip, q8 is borderline, q4 is the live format.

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
