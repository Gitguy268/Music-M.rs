<div align="center">

<img src="docs/hero.png" width="820" alt="">

# Music-M.rs · Windows 实时伴奏版

**中文** · [English](README.en.md)

Google Magenta RealTime 3 的 Rust 实现，**在 Windows 笔记本上完整跑通并实测实时**。
给它一句风格提示词和一段你的声音，它每 40 毫秒回一段伴奏，**不含你的原声**。

[![我们的代码: MIT](https://img.shields.io/badge/our%20code-MIT-green)](LICENSE-MIT)
[![上游: Apache-2.0](https://img.shields.io/badge/upstream-Apache--2.0-blue)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/rust-2024-black)](Cargo.toml)
[![Release](https://img.shields.io/badge/release-v0.2.0-brightgreen)](https://github.com/superalp1985/Music-M.rs/releases)

仓库：<https://github.com/superalp1985/Music-M.rs>

</div>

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

## 快速开始

**一键安装包**：下载 [Releases](https://github.com/superalp1985/Music-M.rs/releases) 的 `Music-M-live-win64.zip`，解压后运行 `install.bat`，桌面会出现启动快捷方式和本仓库主页快捷方式。

```bat
:: 手动启动
start_server.bat      :: 启动服务（q8 权重）
start_client.bat      :: 启动原生客户端，可拖一个 WAV 进去
```

```bat
:: 或者直接用命令行
set MUSIC_M_DECODE_HALF=0
music-m.exe serve --model <模型目录> --quant q8 --port 7383
python tools/live_native.py --file your_track.wav
```

原生客户端依赖 `PySide6`、`numpy`、`sounddevice`、`websocket-client`。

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
music-m.exe generate --model <模型目录> --quant q8 ^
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

```
crates/music-m-core   模型与编解码：transformer、SpectroStream、MusicCoCa、线程池
crates/music-m-gpu    GPU 侧：wgpu 计算内核、GEMM、STFT、引擎
crates/music-m-cli    命令行：serve / generate / jitter / bench
crates/music-m-web    浏览器端（WebAssembly）
tools/live_native.py  原生实时客户端
tools/live_native_test.py  客户端实时自测
web/                  浏览器界面
package/              一键安装包脚本：install.bat、start_all.bat、mkshortcut.ps1
docs/                 配图与上游文档备份
```

## 协议

- 本仓库新增的代码（原生客户端、实时调度、GPU 原语、性能改动）以 **MIT** 授权，见 [LICENSE-MIT](LICENSE-MIT)。
- 上游代码保持 **Apache-2.0**，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
- 模型权重为 CC-BY-4.0，托管在 Hugging Face。
