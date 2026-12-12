<div align="center">

<img src="docs/hero.png" width="820" alt="">

# Music-M.rs · Real-Time Accompaniment on Windows

[中文](README.md) · **English**

Google's Magenta RealTime 3 rebuilt in Rust, **running live on a Windows laptop and measured in real time**.
Give it a style prompt and your own sound; it answers with accompaniment every 40 ms, **without your own voice in it**.

[![Our code: MIT](https://img.shields.io/badge/our%20code-MIT-green)](LICENSE-MIT)
[![Upstream: Apache-2.0](https://img.shields.io/badge/upstream-Apache--2.0-blue)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/rust-2024-black)](Cargo.toml)
[![Release](https://img.shields.io/badge/release-v0.2.0-brightgreen)](https://github.com/superalp1985/Music-M.rs/releases)

Repository: <https://github.com/superalp1985/Music-M.rs>

</div>

## Results

| Metric | Result |
| --- | --- |
| End-to-end time per frame (q8) | 86.9 ms → **35.6 ms** |
| Real-time factor | 2.17× → **0.89×** |
| Continuous live playback | 388 frames in 16 s, **0 underruns, 0 dropped frames** |
| Prompts | all **12 presets take effect**, switching in 2.3–2.7 s |
| STFT (480×960 DFT) | 4.407 ms (CPU) → **0.247 ms (GPU)** |
| Encoder as a whole | 17.5 ms → **14.3 ms** |
| Offline full-song accompaniment | 259.5 s of a cappella, 6487 frames, 39.6 ms/frame, RTF 0.99 |
| Browser UI regression tests | **45 / 45 passing** |

## What we built

Upstream is a Rust rewrite of Google's Magenta RealTime 3. Its author states in the README that **on Linux and Windows only unit tests were run, no music was ever made there, and the CPU codec is slower on those platforms**. This repository turns it into an application that genuinely works on Windows.

**1. A complete Windows port**

- The whole chain runs on Windows + NVIDIA (Vulkan): GPU transformer, CPU SpectroStream, MusicCoCa text encoding, the 40 ms frame loop and audio output.
- Real-time performance went from "cannot keep up" to **steady real time**: 86.9 ms → 35.6 ms per frame end to end, RTF 2.17× → 0.89×.

**2. A front end you can actually use**

- **Native client** (PySide6 + PortAudio), no browser: prompt, 12 presets, role selection, five parameter sliders, recording, status bar, indicator lights.
- **The browser page works too**: it follows the upstream 200 ms schedule, and all 45 UI regression tests pass.
- An open window does not slow generation down: 388 frames in 16 s, 0 underruns, 0 dropped frames.

**3. Technical changes**

| Change | What it does | Effect |
| --- | --- | --- |
| x86 CPU codec | Conv / ConvTranspose rewritten as implicit GEMM on `gemm`, separate thread pools for decode and encode | q8 end to end 86.9 → 35.6 ms |
| GPU STFT | The encoder's 480×960 DFT moved to a second GPU device | 4.407 → 0.247 ms, encoder 17.5 → 14.3 ms |
| GPU GEMM primitives | WGSL tiled / direct f32 GEMM, benchmarked on 752 real codec workloads | 11.0 ms for a whole frame in a single pass |
| Real-time scheduling | MMCSS Pro Audio thread characteristics + high priority | the live thread is not preempted by background work |
| Input queueing | Input frames are queued instead of overwriting the oldest one | stable queue depth, no debt |
| Session handling | Single session + START takeover + release when idle | an old page can no longer hold the model |
| Style encoding | MusicCoCa is loaded once per session | prompt switch in 2.3–2.7 s |
| Jitter measurement | The `jitter` subcommand records p50 / p95 / p99 / max and 40 ms overruns | real-time judged by p99, not by the mean |
| Output format | 16 / 24 / 48 kHz, mono / stereo on the playback side | sound card load tuned to the machine |

## The interface

The native client (PySide6 + PortAudio), no browser involved.

<img src="docs/native-ui.png" width="820" alt="Native client: prompt applied, 0 underruns">

- **START / STOP**: start and stop accompaniment. One session at a time; pressing START takes the model over.
- **File / Microphone**: accompany a WAV file or a live microphone.
- **ACTIVE ROLES**: AUTO, or pick DRUMS / BASS / OTHER by hand.
- **PROMPT + 12 presets**: the style prompt. The "风格" panel shows the 12 style tokens the server returns, so you can see it took effect.
- **Five sliders**: accompaniment volume, style strength, audio guidance, role strength, style levels.
- **Indicator lights**: one for input, one for accompaniment. They blink while there is sound and go dark when there is none.
- **Save recording**: write the accompaniment to a WAV file.
- **Status bar**: queue, time per frame, real-time factor, decode time, underruns, frames played.

## Quick start

**One-click installer**: download `Music-M-live-win64.zip` from [Releases](https://github.com/superalp1985/Music-M.rs/releases), unzip it and run `install.bat`. A launch shortcut and a shortcut to this repository appear on your desktop.

```bat
:: start by hand
start_server.bat      :: starts the server (q8 weights)
start_client.bat      :: starts the native client; you can drop a WAV onto it
```

```bat
:: or from the command line
set MUSIC_M_DECODE_HALF=0
music-m.exe serve --model <model folder> --quant q8 --port 7383
python tools/live_native.py --file your_track.wav
```

The native client needs `PySide6`, `numpy`, `sounddevice` and `websocket-client`.

Optional environment variables:

| Variable | Effect |
| --- | --- |
| `MUSIC_M_DECODE_HALF=0` | The decoder synthesises one channel only, leaving more real-time headroom |
| `MUSIC_M_TRACE=1` | Print time per frame, p99 worst case, queue and dropped frames |
| `MUSIC_M_CPU_STFT=1` | Fall back to the CPU for the encoder STFT |

The output format lives at the top of `tools/live_native.py`: `OUT_SR` (16000 / 24000 / 48000), `OUT_CH` (1 / 2), `OUT_N`.
The default is 16 kHz mono 16 bit, the lightest load for the sound card; for full quality set `OUT_SR = 48000` and `OUT_CH = 2`.

## Offline full-song accompaniment

Give it an a cappella track and it generates the whole accompaniment:

```bat
music-m.exe generate --model <model folder> --quant q8 ^
  --input-audio vocal.wav --role bass+drums+other ^
  --prompt "mandopop, asian pop, emotional piano ballad, lush strings, soft rock drums, clean electric guitar, warm bass" ^
  -o accompaniment.wav
```

Measured: a 259.5 s a cappella track, 6487 frames, 39.6 ms/frame, RTF 0.99, output aligned to the vocal frame by frame.

## How it works

<img src="docs/pipeline.png" width="820" alt="">

| Stage | What it does | Where it runs |
| --- | --- | --- |
| Transformer (encoder / temporal decoder / depth decoder) | Turns style, role and input audio into 12 music tokens every 40 ms | GPU (wgpu: Vulkan / DX12 / Metal / WebGPU) |
| SpectroStream | Audio ↔ tokens | CPU, in parallel with the GPU |
| MusicCoCa | Turns a text prompt into 12 style tokens | CPU, loaded once per session |

The frame loop runs at most a few frames ahead of the clock, and the audio output thread consumes the queue directly: no scheduling, no accumulating debt.

## Prompts

All 12 built-in presets take effect, and the output changes clearly with the prompt:

| Preset | Spectral centroid | Energy above 4 kHz |
| --- | --- | --- |
| 04 Cinematic | 2053 Hz | 0.3% |
| 11 Djembe and dunun | 1888 Hz | 0.4% |
| 03 Rock | 3272 Hz | 2.7% |
| 08 Hyper-normal | 4184 Hz | 13.7% |
| 12 Neon monsoon | 4138 Hz | 7.1% |

All 12 presets are in `PRESETS` in `tools/live_native.py`.

## Layout

```
crates/music-m-core   Model and codec: transformer, SpectroStream, MusicCoCa, thread pools
crates/music-m-gpu    GPU side: wgpu compute kernels, GEMM, STFT, engine
crates/music-m-cli    Command line: serve / generate / jitter / bench
crates/music-m-web    Browser build (WebAssembly)
tools/live_native.py  Native real-time client
tools/live_native_test.py  Real-time self-test for the client
web/                  Browser interface
package/              One-click installer scripts: install.bat, start_all.bat, mkshortcut.ps1
docs/                 Artwork and upstream document backups
```

## Licences

- The code added in this repository (native client, real-time scheduling, GPU primitives, performance work) is **MIT**, see [LICENSE-MIT](LICENSE-MIT).
- Upstream code stays **Apache-2.0**, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Model weights are CC-BY-4.0 and hosted on Hugging Face.
