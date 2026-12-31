<div align="center">

<img src="web/icon.svg" width="72" alt="">

# Music-M.rs

Google's Magenta RealTime 3 live music model, rebuilt in Rust. It plays along with you in real time on a laptop GPU, and it also runs in a browser tab.

[Try it in the browser](https://gitguy268.github.io/Music-M.rs/) · [Weights on Hugging Face](https://huggingface.co/Lucasgitguy-co/Music-M.rs) · [Install](#install) · [Use](#use) · [Windows](#windows) · [Results](#results) · [How it works](#how-it-works)

[![CI](https://github.com/Gitguy268/Music-M.rs/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/Music-M.rs/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![Weights: CC-BY-4.0](https://img.shields.io/badge/weights-CC--BY--4.0-orange)](https://huggingface.co/Lucasgitguy-co/Music-M.rs)
[![Rust 2024](https://img.shields.io/badge/rust-2024-black)](Cargo.toml)

<img src="docs/screenshot.png" width="640" alt="The Music-M.rs web page after making 6 seconds of music from the prompt funky bass and drums">

</div>

[Magenta RealTime 3](https://huggingface.co/google/magenta-realtime-3) is a 2.3B parameter model from Google DeepMind. You give it a style (text like "funky bass and drums", or a piece of audio) and optionally a track to accompany, and it streams 48 kHz stereo music back, 40 ms at a time. Google's runtime is Python with MLX, JAX and C++ and runs on Apple computers. I rewrote all three parts of the model in Rust:

| part | what it does | where it runs here |
| --- | --- | --- |
| the transformer (encoder, temporal decoder, depth decoder) | turns style, role and input audio into 12 music tokens per 40 ms | GPU through wgpu: Metal, Vulkan, DX12 or WebGPU |
| SpectroStream | turns audio into tokens and tokens into audio | CPU, beside the GPU |
| MusicCoCa | turns a text or audio prompt into 12 style tokens | CPU, a small TFLite interpreter for Google's own files |

The same code builds for the command line, for a local live server and for the browser through WebAssembly.

## Install

Download the zip for your system from [Releases](https://github.com/Gitguy268/Music-M.rs/releases), or build it yourself (Rust 1.90 or later):

```sh
cargo install --git https://github.com/Gitguy268/Music-M.rs music-m
```

Then get the weights. The `q4` folder is the fast one; `q8` and `f16` are bigger and closer to the original.

```sh
hf download Lucasgitguy-co/Music-M.rs --include "q4/*" "spectrostream/*" "musiccoca/*" --local-dir model
```

## Use

Make 20 seconds of music from a text prompt:

```sh
music-m generate --prompt "funky bass and drums" --duration 20 -o funk.wav
```

Play a bass line along with a track you have, and mix the two:

```sh
music-m generate --input-audio song.wav --prompt "flute" --role bass --mix -o with-bass.wav
```

Other options are `--quant q4|q8|f16`, `--style-audio file.wav`, `--temperature`, `--top-k`, `--cfg-musiccoca`, `--cfg-audio`, `--cfg-role`, `--seed` and `--model <folder>`. `--role` takes the parts Google trained: bass, drums, other, and the combinations bass+drums, bass+other, drums+other and bass+drums+other.

Play live. `music-m serve` listens on 127.0.0.1:7383. A page sends the input track over a WebSocket and gets the accompaniment back as it is made, and it can change the prompt, part and guidance while playing. The protocol is described at the top of [serve.rs](crates/music-m-cli/src/serve.rs), and [tools/live_client.mjs](tools/live_client.mjs) is a small client.

```sh
music-m serve --quant q4
node tools/live_client.mjs song.wav live.wav 30
```

From a clone of this repository, `music-m serve` also has a page of its own at http://127.0.0.1:7383/, in Chinese and English.

Measure your computer. `jitter` times every frame, because live music breaks on the slowest frame and not on the average:

```sh
music-m bench --quant q4
music-m jitter --quant q4
```

Make the weights yourself from Google's download (one minute per format):

```sh
hf download google/magenta-realtime-3 --local-dir google-mrt3
music-m calibrate --from google-mrt3 --audio some-music.wav --out imatrix.safetensors
music-m convert --from google-mrt3 --to model --format "q4,dep=q8,embed=q8" --name q4 --imatrix imatrix.safetensors
music-m convert --from google-mrt3 --to model --format f16
```

### In a browser

The [web page](https://gitguy268.github.io/Music-M.rs/) loads the weights from Hugging Face into the tab (1.4 GB plus 0.6 GB for text prompts, cached after the first time) and makes music on your GPU. It needs a browser with WebGPU, such as a recent Chrome, Edge or Safari. To run it from your own copy of the weights:

```sh
tools/build_web.sh
python3 tools/serve_dev.py --model model
```

The engine is a wasm-bindgen package; [web/worker.js](web/worker.js) shows how to drive it. [webia](https://github.com/Gitguy268/webia) uses it for its Music mode: in the tab ([PR #4](https://github.com/Gitguy268/webia/pull/4)), and live from a USB stick through `webia-serve`, which downloads the release binary and passes the WebSocket through ([PR #5](https://github.com/Gitguy268/webia/pull/5)).

## Windows

[superalp1985](https://github.com/superalp1985) made live playing work on Windows with an NVIDIA GPU, in [PR #2](https://github.com/Gitguy268/Music-M.rs/pull/2): a faster codec on x86 processors, part of the encoder on the GPU, the live page and a desktop client. I have no Windows computer, so the numbers here are theirs and I have not repeated them.

| RTX 4070 Laptop, q8 | before | after |
| --- | --- | --- |
| end to end, per frame (under 40 ms is real time) | 86.9 ms | 35.6 ms |
| 30 s live session, 750 frames, 200 ms buffer | | 13 frames late, worst 81 ms |

To build it from source, install [Rust](https://rustup.rs), clone this repository and double-click `install.bat`. It builds the program and downloads about 3.3 GB of q8 weights from hf-mirror.com, a mirror of Hugging Face. Then `start.bat` starts the server and opens the page.

The desktop client plays without a browser. It needs Python, and most of its text is in Chinese. With the server running:

```bat
pip install PySide6 numpy sounddevice websocket-client
python tools\live_native.py --file your_track.wav
```

It plays 16 kHz mono by default, which is lighter for the sound card. For full quality, change `OUT_SR`, `OUT_CH` and `OUT_N` at the top of [live_native.py](tools/live_native.py).

These variables help when playback stutters. Set them before you start the server:

| variable | effect |
| --- | --- |
| `MUSIC_M_DECODE_HALF=0` | makes only the left channel, which leaves more time per frame |
| `MUSIC_M_TRACE=1` | prints where the time goes, every 25 frames |
| `MUSIC_M_CPU_STFT=1` | moves the encoder's STFT back to the CPU |

superalp1985 also offers a ready-made installer in [their own repository](https://github.com/superalp1985/Music-M.rs/releases). I did not build or check those files. Their full notes, in Chinese and English, are in [the earlier README](https://github.com/Gitguy268/Music-M.rs/blob/8b7959e/README.md).

## Results

I compared every part against Google's own code (MLX, float32) on the same inputs, saved by the scripts in [tools/](tools).

| check | result |
| --- | --- |
| transformer on the CPU, float32, 80 frames | logits within 1.7e-4, sampled tokens 960 of 960 the same |
| SpectroStream decoder, Google's float32 files | 91.7 dB SNR |
| SpectroStream encoder | 972 of 972 codes the same |
| whole system, 80 frames with an input track | 16 bit output within 1 step of MLX |
| MusicCoCa text and audio style tokens, tokenizer on 17 tricky prompts | all the same |
| GPU, f16 weights, f16 codec | 960 of 960 tokens the same teacher-forced; 80 free-running frames identical to MLX; codec 69.5 dB |
| GPU, q8 weights | 96.9% of tokens the same teacher-forced |
| GPU, q4 weights (`q4,dep=q8,embed=q8`) | 86.8% of tokens the same teacher-forced |

Teacher-forced means each format gets the reference tokens as input and I check which token it would pick, so one difference does not carry into the next frames. Free-running output always drifts from the reference once one token differs, so for q8 and q4 I also checked that the music still follows the prompt, with MusicCoCa's similarity between the audio and the prompt (higher is closer):

| prompt (10 s, seed 7) | f16 | q8 | q4 | closest other prompt (q4) |
| --- | --- | --- | --- | --- |
| funky bass and drums | 0.41 | 0.39 | 0.39 | 0.06 |
| ambient piano | 0.24 | 0.25 | 0.22 | 0.09 |
| heavy metal guitar | 0.21 | 0.36 | 0.30 | 0.09 |

Speed on a MacBook Air M4 (10 core GPU, 16 GB), measured with v0.1.0. Under 40 ms per frame is real time:

| weights | size | transformer | end to end, codec beside it |
| --- | --- | --- | --- |
| q4 | 1.4 GB | 34.0 ms | 34.9 ms, live |
| q8 | 2.5 GB | 44 ms | not live |
| f16 | 4.6 GB | 70 ms | not live |
| q4 in Chromium (WebGPU and wasm) | 1.4 GB | 35 ms | about 62 ms |

A 36 second live session through `music-m serve` with a 200 ms playback buffer had no late frames.

### Tested

| what | how |
| --- | --- |
| parity with Google's MLX code | `cargo test --release` with the golden data, on an M4 |
| generate, serve, bench, convert, calibrate, score | run on macOS 27, Apple M4, Metal |
| web page | Playwright Chromium with WebGPU on the M4: load, text prompt, generate, save |
| live mode | `tools/live_client.mjs` streaming a 36 s track in real time |
| in webia, in the tab | Playwright Chromium, model folder through `webia-serve`: 10 s from a prompt in 23 s, MusicCoCa 0.386 to the prompt; a bass part along with a track |
| in webia, live | the v0.1.0 macOS release binary downloaded by `webia-serve`, Chromium's fake microphone: 30 s with no gaps at 35 ms per 40 ms |

### Not tested

| what | why |
| --- | --- |
| Linux and Windows builds | I have only made music on a Mac. CI runs the unit tests on Ubuntu, and superalp1985 tested live playing on [Windows](#windows) |
| NVIDIA, AMD and Intel GPUs | I only have an Apple GPU; the NVIDIA results are superalp1985's, and nobody has reported AMD or Intel |
| Safari and Firefox | only Chromium was driven |
| style from audio in the browser | the page only offers text prompts |

<details>
<summary><h2 id="how-it-works">How it works</h2></summary>

Each 40 ms frame:

1. 24 conditioning tokens are built: 12 style tokens from MusicCoCa (6 used by default), 8 SpectroStream codes of the input track (or "masked"), the part, and three guidance values that the model takes as tokens.
2. The encoder (10 layers, width 3072, attention over the last 50 frames with sink logits) reads them. The temporal decoder (10 layers) reads the previous frame's 12 output tokens and attends to the encoder. The depth decoder (6 layers, width 1024) then picks the 12 output tokens one after another, with top-k sampling and Gumbel noise that copies numpy's random generator, so a seed gives the same music as Google's code.
3. SpectroStream's decoder turns the 12 tokens into a spectrogram and an inverse STFT turns that into 1920 stereo samples.

On the GPU the whole step is one compute pass of about a thousand small kernels written in WGSL ([kernels.rs](crates/music-m-gpu/src/kernels.rs)): matrix times vector for q4, q8 and f16, RMS and layer norm, RoPE and the key/value cache, attention, and the sampler. Only the 12 tokens are read back. The matrix kernels reach about 100 GB/s on the M4, near its memory bandwidth, which is what sets the speed. The CPU decodes frame t while the GPU makes frame t+1.

The q4 format stores 32 weights in 16 bytes with one f16 scale. Not every part takes 4 bits equally well: the depth decoder and the token embeddings stay at 8 bits, and the 4 bit rounding is weighted by how strongly each input column is used, measured with `music-m calibrate`. That took token agreement from 63% to 87% for 5% more size. [docs/FORMAT.md](docs/FORMAT.md) describes the files and [docs/PROGRESS.md](docs/PROGRESS.md) the measurements.

In the browser one worker runs the GPU, and two more decode the left and right channel, because the two halves of SpectroStream's decoder are independent.

</details>

## Licence

The code is Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). superalp1985's additions are MIT, see [LICENSE-MIT](LICENSE-MIT). It is a translation of Google's Apache-2.0 [magenta-realtime](https://github.com/magenta/magenta-realtime) and [sequence-layers](https://github.com/google/sequence-layers) code.

The weights are Google's, under CC-BY-4.0 and Google's terms of use, which are on the [model card](https://huggingface.co/Lucasgitguy-co/Music-M.rs). Google claims no rights in the music you make, and you are responsible for it: don't use it to copy or infringe other people's work. This project is not made or endorsed by Google.
