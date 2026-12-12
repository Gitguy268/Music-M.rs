<div align="center">

<img src="docs/hero.png" width="820" alt="">

# Music-M.rs · Windows 实时伴奏 / Real-Time Accompaniment on Windows

**中文** · **English**（同一文件双语 / bilingual in one file）

Google Magenta RealTime 3 的 Rust 实现，**在 Windows 笔记本上完整跑通并实测实时**。
给它一句风格提示词和一段你的声音，它每 40 毫秒回一段伴奏，**不含你的原声**。

Google's Magenta RealTime 3 rebuilt in Rust, **running live on a Windows laptop and measured in real time**.
Give it a style prompt and your own sound; it answers with accompaniment every 40 ms, **without your own voice in it**.

[![我们的代码 / Our code: MIT](https://img.shields.io/badge/our%20code-MIT-green)](LICENSE-MIT)
[![上游 / Upstream: Apache-2.0](https://img.shields.io/badge/upstream-Apache--2.0-blue)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/rust-2024-black)](Cargo.toml)
[![Release](https://img.shields.io/badge/release-v1.0.0-brightgreen)](https://github.com/superalp1985/Music-M.rs/releases)

**仓库 / Repository：<https://github.com/superalp1985/Music-M.rs>**

[⬇ 下载一键安装包（4 个文件）/ Download the installer (4 files)](https://github.com/superalp1985/Music-M.rs/releases/latest)

自带 Python 运行时与全部依赖，自带 q8 模型权重，不需要另外安装或下载任何东西。
Python runtime, all dependencies and the q8 weights ship with the package; nothing else to install or download.

</div>

---

# 中文

## 成果

| 指标 | 结果 |
| --- | --- |
| 端到端每帧耗时（q8） | 86.9 ms → **35.6 ms** |
| 实时比 RTF | 2.17× → **0.89×** |
| 连续实时播放 | 16 秒 388 帧，**欠载 0、丢帧 0** |
| 提示词生效 | 12 个预设 **全部生效**，切换 2.3–2.7 秒 |
| STFT（480×960 DFT） | 4.407 ms（CPU）→ **0.247 ms（GPU）** |
| 编码器整体 | 17.5 ms → **14.3 ms** |
| 离线整曲伴奏 | 259.5 秒清唱，6487 帧，39.6 ms/帧，RTF 0.99 |
| 浏览器界面回归测试 | **45 / 45 通过** |

## 我们做成了什么

上游是 Google Magenta RealTime 3 的 Rust 重写，作者在 README 里写明：**Linux 与 Windows 只跑过单元测试，没有实际制作过音乐，CPU codec 在这两个平台更慢**。本仓库把它做成了一个在 Windows 上真正能用的应用。

**1. Windows 完整移植**

- 在 Windows + NVIDIA（Vulkan）上把整条链路跑通：GPU transformer、CPU SpectroStream、MusicCoCa 文本编码、40 ms 帧循环、音频输出。
- 实时性能从「跑不动」做到**稳定实时**：端到端每帧 86.9 ms → 35.6 ms，RTF 2.17× → 0.89×。

**2. 真正能用的前端**

- **原生客户端**（PySide6 + PortAudio）：不经过浏览器，提示词、12 个预设、角色选择、五个参数滑块、录音、状态栏、指示灯一应俱全。
- **浏览器界面**同样可用：按上游 200 ms 排期，45 项界面回归测试全部通过。
- 界面开着也不会拖慢生成：连续 16 秒 388 帧，欠载 0、丢帧 0。
- 两个前端都直接显示本仓库地址，点一下就打开项目主页。

**3. 技术调整**

| 调整 | 做了什么 | 效果 |
| --- | --- | --- |
| x86 CPU codec | `gemm` 隐式 GEMM 重写 Conv / ConvTranspose，解码与编码各用独立线程池 | q8 端到端 86.9 → 35.6 ms |
| GPU STFT | 编码器 480×960 DFT 搬到 GPU 第二设备 | 4.407 → 0.247 ms，编码器 17.5 → 14.3 ms |
| GPU GEMM 原语 | WGSL tiled / direct f32 GEMM，用真实 codec 的 752 个负载做基准 | 整帧单 pass 11.0 ms |
| 实时调度 | MMCSS Pro Audio 线程类别 + 高优先级 | 实时线程不被后台抢占 |
| 输入排队 | 输入帧进队列，不再覆盖最旧帧 | 队列深度稳定，不积欠账 |
| 会话管理 | 单会话 + START 抢占 + 空闲释放 | 旧页面不会占住模型 |
| 风格编码 | MusicCoCa 整个会话只加载一次 | 提示词切换 2.3–2.7 秒 |
| 抖动测量 | `jitter` 子命令记录 p50 / p95 / p99 / max 与 40 ms 超限 | 用 p99 而不是平均值判断实时性 |
| 输出规格 | 播放端 16 / 24 / 48 kHz、单声道 / 立体声可调 | 声卡负担可按机器调 |

## 界面

原生客户端（PySide6 + PortAudio），不经过浏览器。

<img src="docs/native-ui.png" width="820" alt="原生客户端：提示词已生效，欠载 0">

- **START / STOP**：开始与停止伴奏，一次只能跑一个会话，点 START 直接接管。
- **文件 / 麦克风**：伴奏对象可以是 WAV 文件，也可以是实时麦克风。
- **ACTIVE ROLES**：AUTO 或手动选 DRUMS / BASS / OTHER。
- **PROMPT + 12 个预设**：风格提示词，右侧「风格」显示服务端回传的 12 层风格 token，确认已生效。
- **五个滑块**：伴奏音量、风格强度、原声跟随、角色强度、风格层数。
- **指示灯**：输入与伴奏各一个，有声就闪，没声就灭。
- **保存录音**：把这一段伴奏存成 WAV。
- **状态栏**：队列、每帧耗时、实时比、解码耗时、欠载、已播帧数。
- **仓库地址**：标题栏右侧与右侧面板底部各一处，点击打开 <https://github.com/superalp1985/Music-M.rs>。

## 快速开始

**一键安装**（Windows 10/11，64 位，NVIDIA 显卡）

1. 在 [Releases](https://github.com/superalp1985/Music-M.rs/releases) 页面把 **4 个文件全部下载到同一个文件夹**：
   - `Music-M-live-win64-app.zip`（服务、客户端、界面、安装器、启动器）
   - `Music-M-weights-A.zip`、`Music-M-weights-B.zip`、`Music-M-weights-C.zip`（q8 模型权重分卷，共约 3.4 GB）
2. 解压 `Music-M-live-win64-app.zip`。
3. 双击 **`Music-M Setup.exe`**：解压权重、校验 15 个模型文件、在桌面建两个快捷方式。
4. 双击 **`Music-M Live.exe`**（或桌面上的 `Music-M Live`）启动。

装完就能用：**不需要装 Python，不需要装任何依赖，不需要另外下载模型**。包里没有任何 `.bat` 脚本，安装器和启动器都是独立 exe。

```bat
:: 或者直接用命令行
set MUSIC_M_DECODE_HALF=0
music-m.exe serve --model models\Music-M.rs --quant q8 --port 7383
client\live_native.exe --file your_track.wav
```

**自检**：服务起来以后，用打包好的客户端跑一遍真实伴奏并输出统计：

```bat
client\live_native.exe --file your_track.wav --selftest 15 --selftest-out result.json
```

`result.json` 里是已播帧数、欠载、丢帧、每帧耗时、风格 token 层数。

客户端已经用 PyInstaller 打成独立 exe（`client\live_native.exe`），PySide6、numpy、sounddevice、PortAudio、websocket-client 全部随包。源码在 `tools/live_native.py`，只有想改客户端时才需要 Python。

可选环境变量：

| 变量 | 作用 |
| --- | --- |
| `MUSIC_M_DECODE_HALF=0` | 解码器只合成一个声道，实时余量更大 |
| `MUSIC_M_TRACE=1` | 打印每帧耗时、p99 最差值、队列与丢帧 |
| `MUSIC_M_CPU_STFT=1` | 编码器 STFT 回退到 CPU |

输出规格在 `tools/live_native.py` 顶部：`OUT_SR`（16000 / 24000 / 48000）、`OUT_CH`（1 / 2）、`OUT_N`。
默认 16 kHz 单声道 16 bit，声卡负担最低；想要高音质就改成 `OUT_SR = 48000`、`OUT_CH = 2`。

## 离线整曲伴奏

给一段清唱，生成完整伴奏：

```bat
music-m.exe generate --model models\Music-M.rs --quant q8 ^
  --input-audio vocal.wav --role bass+drums+other ^
  --prompt "mandopop, asian pop, emotional piano ballad, lush strings, soft rock drums, clean electric guitar, warm bass" ^
  -o accompaniment.wav
```

实测：一段 259.5 秒的清唱，6487 帧，39.6 ms/帧，RTF 0.99，输出与清唱逐帧对齐。

## 工作方式

<img src="docs/pipeline.png" width="820" alt="">

| 环节 | 做什么 | 跑在哪 |
| --- | --- | --- |
| Transformer（编码器 / 时序解码器 / 深度解码器） | 把风格、角色和输入音频变成每 40 ms 12 个音乐 token | GPU（wgpu：Vulkan / DX12 / Metal / WebGPU） |
| SpectroStream | 音频 ↔ token | CPU，与 GPU 并行 |
| MusicCoCa | 把文字提示词变成 12 个风格 token | CPU，整个会话只加载一次 |

帧循环最多领先时钟若干帧，音频输出线程直接吃队列，不排期、不攒欠账。

## 提示词

12 个内置预设，全部实测生效，输出随提示词明显变化：

| 预设 | 频谱质心 | 4 kHz 以上能量 |
| --- | --- | --- |
| 04 电影感 | 2053 Hz | 0.3% |
| 11 金贝鼓与敦敦鼓 | 1888 Hz | 0.4% |
| 03 摇滚 | 3272 Hz | 2.7% |
| 08 超常态 | 4184 Hz | 13.7% |
| 12 霓虹季风 | 4138 Hz | 7.1% |

完整 12 个预设见 `tools/live_native.py` 的 `PRESETS`。

## 目录

仓库：

```
crates/music-m-core   模型与编解码：transformer、SpectroStream、MusicCoCa、线程池
crates/music-m-gpu    GPU 侧：wgpu 计算内核、GEMM、STFT、引擎
crates/music-m-cli    命令行：serve / generate / jitter / bench
crates/music-m-web    浏览器端（WebAssembly）
tools/live_native.py  原生实时客户端源码
tools/live_native_test.py  客户端实时自测
web/live/             浏览器界面
package/              installer.py、launcher.py（安装器与启动器的源码）
docs/                 配图与上游文档备份
```

装好的目录：

```
music-m.exe           实时伴奏服务
Music-M Setup.exe     安装器：解压权重、校验、建桌面快捷方式
Music-M Live.exe      启动器：一键起服务 + 客户端
client\live_native.exe  打包好的原生客户端（自带 Python 运行时与全部依赖）
ui\index.html         浏览器界面
models\Music-M.rs\    q8 / spectrostream / musiccoca 权重
icon.ico              图标（音符 + 汉字「粘」）
```

## 协议

- 本仓库新增的代码（原生客户端、实时调度、GPU 原语、性能改动）以 **MIT** 授权，见 [LICENSE-MIT](LICENSE-MIT)。
- 上游代码保持 **Apache-2.0**，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
- 模型权重为 CC-BY-4.0（Google 的权重），随安装包一起分发，原始来源在 Hugging Face。

---

# English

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
- Both front ends show this repository's address; one click opens the project page.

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
- **PROMPT + 12 presets**: the style prompt. The style panel shows the 12 style tokens the server returns, so you can see it took effect.
- **Five sliders**: accompaniment volume, style strength, audio guidance, role strength, style levels.
- **Indicator lights**: one for input, one for accompaniment. They blink while there is sound and go dark when there is none.
- **Save recording**: write the accompaniment to a WAV file.
- **Status bar**: queue, time per frame, real-time factor, decode time, underruns, frames played.
- **Repository address**: shown next to the title and at the bottom of the side panel; clicking it opens <https://github.com/superalp1985/Music-M.rs>.

## Quick start

**One-click install** (Windows 10/11, 64-bit, NVIDIA GPU)

1. From the [Releases](https://github.com/superalp1985/Music-M.rs/releases) page, download **all 4 files into the same folder**:
   - `Music-M-live-win64-app.zip` (server, client, interface, installer, launcher)
   - `Music-M-weights-A.zip`, `Music-M-weights-B.zip`, `Music-M-weights-C.zip` (the q8 weights, about 3.4 GB in total)
2. Unzip `Music-M-live-win64-app.zip`.
3. Double-click **`Music-M Setup.exe`**: it unpacks the weights, verifies all 15 model files and creates two desktop shortcuts.
4. Double-click **`Music-M Live.exe`** (or the `Music-M Live` shortcut on your desktop) to start.

That is all. **No Python to install, no dependencies to install, no model to download separately.** The package ships no `.bat` files at all: both the installer and the launcher are standalone exes.

```bat
:: or from the command line
set MUSIC_M_DECODE_HALF=0
music-m.exe serve --model models\Music-M.rs --quant q8 --port 7383
client\live_native.exe --file your_track.wav
```

**Self-test**: with the server running, drive the packaged client through a real session and write the statistics to a file:

```bat
client\live_native.exe --file your_track.wav --selftest 15 --selftest-out result.json
```

`result.json` holds frames played, underruns, dropped frames, time per frame and the number of style tokens.

The client is a standalone exe built with PyInstaller (`client\live_native.exe`); PySide6, numpy, sounddevice, PortAudio and websocket-client ship with it. The source is `tools/live_native.py`; you only need Python if you want to change the client.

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
music-m.exe generate --model models\Music-M.rs --quant q8 ^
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

Repository:

```
crates/music-m-core   Model and codec: transformer, SpectroStream, MusicCoCa, thread pools
crates/music-m-gpu    GPU side: wgpu compute kernels, GEMM, STFT, engine
crates/music-m-cli    Command line: serve / generate / jitter / bench
crates/music-m-web    Browser build (WebAssembly)
tools/live_native.py  Native real-time client source
tools/live_native_test.py  Real-time self-test for the client
web/live/             Browser interface
package/              installer.py and launcher.py (sources of the installer and the launcher)
docs/                 Artwork and upstream document backups
```

Installed folder:

```
music-m.exe           Live accompaniment server
Music-M Setup.exe     Installer: unpack weights, verify, create desktop shortcuts
Music-M Live.exe      Launcher: starts server + client
client\live_native.exe  Packaged native client (Python runtime and all dependencies included)
ui\index.html         Browser interface
models\Music-M.rs\    q8 / spectrostream / musiccoca weights
icon.ico              Icon (a music note and the character 粘)
```

## Licences

- The code added in this repository (native client, real-time scheduling, GPU primitives, performance work) is **MIT**, see [LICENSE-MIT](LICENSE-MIT).
- Upstream code stays **Apache-2.0**, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Model weights are CC-BY-4.0 (Google's weights). They ship with the installer; the original source is on Hugging Face.
