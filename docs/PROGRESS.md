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

## 2026-12-09 (evening): GPU transformer

`crates/music-m-gpu` runs the whole transformer step on wgpu: one compute pass per
40 ms frame (about a thousand dispatches), top-k sampling on the GPU, one 48-byte
readback. The test is `cargo test --release -p music-m-gpu --test parity_gpu`,
which is teacher-forced: the reference tokens are fed in through `forced`, and the
GPU logits and would-be samples are compared with MLX f32. It then also runs
free and measures speed. M4, 10 GPU cores, 20 frames:

| weights | size | logits max abs diff | rms | token agreement | ms/frame | RTF |
| --- | --- | --- | --- | --- | --- | --- |
| f16 | 4.6 GB | 0.021 | 0.0024 | 120/120 (100%) over 10 frames | 70.4 | 1.76 |
| q8 | 2.4 GB | 0.49 | 0.085 | 234/240 (97.5%) | 43.6 | 1.09 |
| q4 (all matrices) | 1.35 GB | 10.2 | 1.42 | 151/240 (62.9%) | 28.9 | 0.72 |
| q4, depth + embed q8, imatrix | 1.42 GB | 3.5 | 0.46 | 214/240 (89.2%) | 33.6 | 0.84 |

The last row is what `q4/` now holds:
`music-m convert --format q4,dep=q8,embed=q8 --name q4 --imatrix imatrix.safetensors`.
`music-m calibrate` writes the importance file in about a minute: it holds mean
squared inputs per column for the 136 matrices, from three 50-frame settings
(text only, text + audio, role).

Probes (20 frames, depth + embed q8): encoder q4 with temporal q8 gave 94.2%, and
temporal q4 with encoder q8 gave 88.8%, so the temporal decoder is the most
sensitive part. Least-squares scale refit alone did not help (87.1%). Importance
weighting added about 1 point.

The f16 gate (95% or more) passes. Only q4 runs live on this Mac. q8 is just
over real time and f16 is not live.

## 2026-12-09 (night): live natively, wasm + WebGPU in the browser

Gates re-run at 80 frames (teacher-forced, GPU, M4):

| weights | logits max abs diff | rms | token agreement | free-running identical to MLX |
| --- | --- | --- | --- | --- |
| f16 | 0.031 | 0.0026 | 960/960 (100%) | all 80 frames |
| q8 | 0.69 | 0.099 | 930/960 (96.9%) | 0 frames |
| q4 (`q4,dep=q8,embed=q8`, imatrix) | 5.1 | 0.54 | 833/960 (86.8%) | 0 frames |

Codec, converted f16 kernels, against MLX f32: decoder SNR 69.5 dB, encoder
969/972 codes. Google's f32 files: 91.7 dB and 972/972.

The CPU codec now runs each convolution tap as one strided gemm (Accelerate's
cblas_sgemm on macOS, matrixmultiply elsewhere and in wasm), and the ISTFT uses
rustfft. Decoder 170 to 11.0 ms/frame, encoder 9.5 ms/frame.

`music-m bench --quant q4 --frames 150`: transformer alone 34.0 ms/frame;
codec alone 23.6 ms (decoder plus live encoder); transformer with the codec
running beside it 34.7 ms; end to end 34.9 ms/frame, RTF 0.87. Live on the M4.

MusicCoCa similarity of 10 s generations (seed 7) to their own prompt and two
other prompts (`music-m score`):

| prompt | f16 | q8 | q4 | highest other prompt (q4) |
| --- | --- | --- | --- | --- |
| funky bass and drums | 0.406 | 0.386 | 0.386 | 0.063 |
| ambient piano | 0.244 | 0.246 | 0.217 | 0.090 |
| heavy metal guitar | 0.213 | 0.357 | 0.302 | 0.087 |

Browser (`web/`, Playwright Chromium with WebGPU, q4): GPU worker 35 ms/frame,
two codec workers (left and right channel, wasm SIMD) 62 ms/frame each, so
about 62 ms/frame steady (RTF 1.55). An 8 s piece took 17.4 s including the
text prompt. Output scored 0.395 to its prompt, 0.048 to "ambient piano".

## 2026-12-09, late evening: published and in webia

- Hugging Face upload finished: Lucasgitguy-co/Music-M.rs commit 42534e0, 35 files (9.6 GB), public; files answer with CORS for other sites.
- GitHub release v0.1.0: macOS arm64, Linux x86_64, Windows x86_64 zips, music-m-web.zip, SHA256SUMS.
- Pages: deploy-pages v5 could not find the artifact from upload-pages-artifact v5 three runs in a row; moved to v4 + v3 (as in bumva) and Dependabot ignores the newer majors. https://gitguy268.github.io/Music-M.rs/ answers 200.
- webia PR #4 (in the tab, from main): q4 and q8 in the ready list, pinned to 42534e0. Playwright Chromium: 10 s from "funky bass and drums" in 23 s with loading, MusicCoCa 0.386 to the prompt (as native q8), and a bass part along with a 10 s track.
- webia PR #5 (live, stacked on #2): webia-serve downloads the release, checks its SHA-256 and starts `music-m serve`; mic over a WebSocket through /engine/v1/music/live. 30 s with Chromium's fake microphone: 30.2 s of music, 35 ms per 40 ms, no gaps. WebSocket upgrades through webia-serve now need the Webia page's Origin.
