#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原生实时伴奏客户端（PySide6 + PortAudio），沿用旺财的 GUI 栈，不走浏览器。

为什么不用网页：实测只要页面在可见窗口里——哪怕空闲不播放——服务端的 CPU
解码线程就从 32 ms/帧掉到 61 ms/帧，积压无界增长，音频越播越晚。浏览器的
合成器与我们的进程抢资源，原生 Qt 窗口不经过它。

与网页版的区别：
  * 不做「t0 + 200ms + 40·i」排期。收到的帧进一个浅队列，音频设备回调直接
    取。服务端慢了就晚一点响，不会攒出几秒欠账。
  * 波形从简：两个指示块，有声才显示，没声直接隐藏，不算音量。
  * 零新依赖：用旺财自带的 Python 3.12（PySide6 / numpy / sounddevice /
    websocket-client 都在里面）。

运行：
  python tools/live_native.py --file your_track.wav
  python tools/live_native.py --file your_track.wav --autostart
  python tools/live_native.py --file your_track.wav --selftest 15 --selftest-out result.json
"""
import argparse
import collections
import json
import os
import sys
import threading
import time
import wave

import numpy as np
import sounddevice as sd
import websocket

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QPushButton, QRadioButton, QSlider,
                               QVBoxLayout, QWidget)

SR = 48000
N = 1920            # 每帧采样数（40 ms）
OUT_SR = 16000      # 播放采样率：48k → 16k，声卡和总线负担降到 1/3
OUT_N = N // 3      # 播放回调的块大小
OUT_CH = 1          # 单声道输出
PREBUF = 3          # 起播前先攒 3 帧（120 ms）
MAXQ = 12           # 队列上限：服务端跑赢时丢最旧的，绝不无限欠账

BG = "#0b0b0c"
PANEL = "#141416"
FG = "#e8e6e1"
DIM = "#8a8984"
ORANGE = "#ef5f21"
GREEN = "#3ddc84"
PURPLE = "#a371f7"

REPO_URL = "https://github.com/superalp1985/Music-M.rs"

PRESETS = [
    ("01 慵懒嘻哈", "lo-fi hip hop, dusty boom bap drums, warm rhodes"),
    ("02 新灵魂乐", "neo soul, warm rhodes chords, laid back drums"),
    ("03 摇滚", "distorted power chords, driving rock drums, picked bass"),
    ("04 电影感", "cinematic strings, sparse piano, soft timpani"),
    ("05 波萨诺瓦", "bossa nova guitar, soft shaker, upright bass"),
    ("06 共鸣吹奏", "resonant breathy flute, airy"),
    ("07 Randy Day Chillhop", "chillhop beat, dusty drums, mellow keys"),
    ("08 超常态", "hyperpop, bright supersaw, punchy 808"),
    ("09 民谣原声吉他", "folky acoustic guitar, soft brushes"),
    ("10 拨弦立贝", "plucked upright bass, warm electric piano"),
    ("11 金贝鼓与敦敦鼓", "djembe and dunun ensemble, hand percussion"),
    ("12 霓虹季风", "neon synthwave, gated drums, wide pads"),
]

QSS = f"""
QWidget {{ background:{BG}; color:{FG}; font-family:'Microsoft YaHei UI'; font-size:9pt; }}
QFrame#panel {{ background:{PANEL}; border-radius:6px; }}
QLabel#title {{ font-size:13pt; font-weight:600; }}
QLabel#dim {{ color:{DIM}; }}
QLabel#val {{ font-family:Consolas; font-size:11pt; }}
QPushButton {{ background:{PANEL}; border:1px solid #26262a; border-radius:4px; padding:5px 10px; }}
QPushButton:hover {{ background:#1d1d20; }}
QPushButton#run {{ background:{ORANGE}; color:#111; font-weight:600; padding:7px 20px; border:none; }}
QPushButton#run:hover {{ background:#ff7a3d; }}
QPushButton:disabled {{ color:#555; }}
QLineEdit {{ background:{PANEL}; border:1px solid #26262a; border-radius:4px; padding:5px 8px;
             font-family:Consolas; }}
QSlider::groove:horizontal {{ height:4px; background:{PANEL}; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:{ORANGE}; border-radius:2px; }}
QSlider::handle:horizontal {{ background:{FG}; width:10px; margin:-4px 0; border-radius:5px; }}
QCheckBox, QRadioButton {{ spacing:5px; }}
"""


def load_wav(path):
    """读 WAV → (n, 2) float32 @48 kHz；不是 48k 就线性插值重采样。"""
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"不支持的位深：{sw * 8} bit")
    x = x.reshape(-1, ch)
    if ch == 1:
        x = np.repeat(x, 2, axis=1)
    elif ch > 2:
        x = x[:, :2]
    if sr != SR:
        m = int(len(x) * SR / sr)
        idx = np.linspace(0, len(x) - 1, m)
        x = np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(2)], axis=1)
    return np.ascontiguousarray(x, dtype=np.float32)


class Player:
    """音频输出：设备回调直接吃队列，不排期，所以不会攒欠账。"""

    def __init__(self):
        self.q = collections.deque()
        self.lock = threading.Lock()
        self.cur = None
        self.pos = 0
        self.gain = 1.0
        self.underruns = 0
        self.played = 0
        self.dropped = 0
        self.live = False
        self.stream = None

    def depth(self):
        with self.lock:
            return len(self.q) + (1 if self.cur is not None else 0)

    def push(self, frame):
        with self.lock:
            while len(self.q) >= MAXQ:
                self.q.popleft()
                self.dropped += 1
            self.q.append(frame)

    def start(self):
        if self.stream is None:
            self.stream = sd.OutputStream(samplerate=OUT_SR, channels=OUT_CH, dtype="int16",
                                          blocksize=OUT_N, callback=self._cb)
            self.stream.start()

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        with self.lock:
            self.q.clear()
        self.cur = None
        self.pos = 0

    def _down(self, frame):
        """48 kHz float32 立体声帧 → 16 kHz 单声道 int16（三点平均），顺带乘音量。"""
        d = frame.reshape(-1, 3, 2).mean(axis=1).mean(axis=1) * (self.gain * 32767.0)
        return np.clip(d, -32768, 32767).astype(np.int16).reshape(-1, 1)

    def _cb(self, outdata, frames, _t, _status):
        filled = 0
        live = False
        while filled < frames:
            if self.cur is None:
                with self.lock:
                    if self.q:
                        self.cur = self._down(self.q.popleft())
                        self.pos = 0
                if self.cur is None:
                    outdata[filled:] = 0
                    self.underruns += 1
                    self.live = False
                    return
            n = min(frames - filled, len(self.cur) - self.pos)
            seg = self.cur[self.pos:self.pos + n]
            outdata[filled:filled + n] = seg
            if n and not live:
                live = bool(seg.any())
            self.pos += n
            filled += n
            if self.pos >= len(self.cur):
                self.cur = None
                self.played += 1
        self.live = live


class Meter(QLabel):
    """指示灯：有声显示，没声隐藏。不算音量大小，不做重绘。

    必须用 QLabel + WA_StyledBackground：裸 QWidget 的样式表背景根本不会
    画出来（曾因此出现「控件可见但屏幕上什么都没有」）。
    """

    def __init__(self, colour):
        super().__init__()
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFixedSize(14, 14)
        self.setStyleSheet(f"background:{colour}; border-radius:7px;")
        self.hide()

    def set_live(self, on):
        if on != self.isHidden():
            return
        self.setVisible(on)


class Win(QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.ws = None
        self.ready = False
        self.playing = False
        self.player = Player()
        self.rec = []
        self.in_live = False
        self.style_tokens = None
        self.stats = {}
        self.status = "未连接"
        self.file = None
        self.file_name = ""
        self.mic_q = collections.deque(maxlen=8)
        self.mic_stream = None
        self.stop_flag = threading.Event()

        self.setWindowTitle("Music-M 实时伴奏")
        self.resize(940, 640)
        self.setMinimumSize(900, 600)
        self.setStyleSheet(QSS)
        self._build()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        # 界面刷新会触发整窗重绘；重绘越勤，显示合成器越忙，笔记本会把功耗
        # 预算从 CPU 挪走，解码线程就从 32 ms 掉到 60 ms。默认 4 fps 足够看
        # 数字，MRT3_NO_UI=1 完全不刷新（用来验证这个假设）。
        if os.environ.get("MRT3_NO_UI") == "1":
            pass
        else:
            self.timer.start(int(os.environ.get("MRT3_UI_MS", "250")))
        if args.file:
            self._set_file(args.file)

    # ------------------------------------------------------------ 界面
    def _dim(self, text, parent=None):
        l = QLabel(text, parent)
        l.setObjectName("dim")
        return l

    def _val(self, text="—"):
        l = QLabel(text)
        l.setObjectName("val")
        return l

    def _repo_link(self):
        """仓库地址：可点击，点开走系统浏览器。"""
        l = QLabel(f'<a href="{REPO_URL}" style="color:{ORANGE};text-decoration:none">'
                   f'{REPO_URL.replace("https://", "")}</a>')
        l.setObjectName("dim")
        l.setTextFormat(Qt.RichText)
        l.setOpenExternalLinks(True)
        l.setToolTip(REPO_URL)
        return l

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 12, 14, 10)
        outer.setSpacing(8)

        top = QHBoxLayout()
        t = QLabel("MUSIC-M 实时伴奏")
        t.setObjectName("title")
        top.addWidget(t)
        top.addSpacing(10)
        top.addWidget(self._repo_link())
        top.addStretch(1)
        self.lbl_net = self._dim(self.status)
        top.addWidget(self.lbl_net)
        outer.addLayout(top)

        # 指示灯紧跟标签放在左边。之前用 QGridLayout + 列拉伸，灯被推到窗口
        # 最右边缘（x≈908），14 px 的点根本看不见——「灯没亮」就是这么来的。
        meters = QVBoxLayout()
        meters.setSpacing(4)
        for name, colour, attr in (("输入", PURPLE, "m_in"), ("伴奏", GREEN, "m_out")):
            row = QHBoxLayout()
            row.setSpacing(8)
            row.addWidget(self._dim(name))
            lamp = Meter(colour)
            setattr(self, attr, lamp)
            row.addWidget(lamp)
            row.addStretch(1)
            meters.addLayout(row)
        outer.addLayout(meters)

        body = QHBoxLayout()
        body.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(8)
        body.addLayout(left, 1)

        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(290)
        pr = QVBoxLayout(panel)
        pr.setContentsMargins(12, 12, 12, 12)
        pr.setSpacing(8)
        body.addWidget(panel)
        outer.addLayout(body, 1)

        # 走带
        tr = QHBoxLayout()
        tr.setSpacing(8)
        self.btn = QPushButton("● START")
        self.btn.setObjectName("run")
        self.btn.clicked.connect(self._toggle)
        tr.addWidget(self.btn)
        self.rb_file = QRadioButton("文件")
        self.rb_mic = QRadioButton("麦克风")
        self.rb_file.setChecked(True)
        tr.addWidget(self.rb_file)
        tr.addWidget(self.rb_mic)
        b = QPushButton("选择文件…")
        b.clicked.connect(self._pick)
        tr.addWidget(b)
        self.lbl_file = self._dim("未选择文件")
        tr.addWidget(self.lbl_file, 1)
        left.addLayout(tr)

        # 角色
        rl = QHBoxLayout()
        rl.setSpacing(10)
        rl.addWidget(self._dim("ACTIVE ROLES"))
        self.chk_auto = QCheckBox("AUTO")
        self.chk_auto.setChecked(True)
        rl.addWidget(self.chk_auto)
        self.chk_role = {}
        for k in ("drums", "bass", "other"):
            c = QCheckBox(k.upper())
            self.chk_role[k] = c
            rl.addWidget(c)
        rl.addStretch(1)
        left.addLayout(rl)

        left.addWidget(self._dim("PROMPT"))
        self.ed_prompt = QLineEdit("plucked upright bass, warm electric piano")
        left.addWidget(self.ed_prompt)

        left.addWidget(self._dim("PRESETS"))
        grid = QGridLayout()
        grid.setSpacing(4)
        for i, (name, p) in enumerate(PRESETS):
            b = QPushButton(name)
            b.setStyleSheet("text-align:left;")
            b.clicked.connect(lambda _c=False, p=p: self._set_prompt(p))
            grid.addWidget(b, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        left.addLayout(grid)

        par = QGridLayout()
        par.setHorizontalSpacing(8)
        par.setVerticalSpacing(2)
        self.sl_vol = self._slider(par, 0, "伴奏音量", 0, 200, 5, 100, "%")
        self.sl_style = self._slider(par, 1, "风格强度", -10, 40, 1, 14, "")
        self.sl_audio = self._slider(par, 2, "原声跟随", 0, 20, 1, 6, "")
        self.sl_role = self._slider(par, 3, "角色强度", -10, 40, 1, 36, "")
        self.sl_lev = self._slider(par, 4, "风格层数", 0, 12, 1, 12, "层")
        left.addLayout(par)
        left.addStretch(1)

        # 右侧
        pr.addWidget(self._dim("录音"))
        self.btn_rec = QPushButton("保存录音")
        self.btn_rec.setEnabled(False)
        self.btn_rec.clicked.connect(self._save_rec)
        pr.addWidget(self.btn_rec)
        self.lbl_rec = self._dim("未录音")
        self.lbl_rec.setWordWrap(True)
        pr.addWidget(self.lbl_rec)
        pr.addSpacing(10)
        pr.addWidget(self._dim("风格"))
        self.lbl_style = self._dim("未生效")
        self.lbl_style.setWordWrap(True)
        pr.addWidget(self.lbl_style)
        pr.addSpacing(10)
        pr.addWidget(self._dim("说明"))
        note = self._dim("· 伴奏里不含你的原声，只有模型生成的部分。\n"
                         "· 服务端慢于实时时会晚一点响，但不会攒出几秒欠账。\n"
                         "· 一次只能跑一个会话；点 START 会直接接管。")
        note.setWordWrap(True)
        pr.addWidget(note)
        pr.addSpacing(10)
        pr.addWidget(self._dim("仓库"))
        pr.addWidget(self._repo_link())
        pr.addStretch(1)

        # 状态栏
        st = QHBoxLayout()
        st.setSpacing(22)
        self.st = {}
        for k, name in (("queue", "队列"), ("ms", "每帧"), ("rtf", "实时比"),
                        ("dec", "解码"), ("under", "欠载"), ("frames", "已播")):
            col = QVBoxLayout()
            col.setSpacing(0)
            col.addWidget(self._dim(name))
            v = self._val()
            col.addWidget(v)
            st.addLayout(col)
            self.st[k] = v
        st.addStretch(1)
        outer.addLayout(st)

    def _slider(self, grid, row, name, lo, hi, step, val, unit):
        grid.addWidget(self._dim(name), row, 0)
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        grid.addWidget(s, row, 1)
        lbl = self._val(f"{self._fmt(s.value(), unit)}")
        lbl.setFixedWidth(56)
        lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        grid.addWidget(lbl, row, 2)
        s.valueChanged.connect(lambda v: lbl.setText(self._fmt(v, unit)))
        if name == "伴奏音量":
            s.valueChanged.connect(lambda v: setattr(self.player, "gain", v / 100.0))
        grid.setColumnStretch(1, 1)
        return s

    @staticmethod
    def _fmt(v, unit):
        return f"{v / 10:g}{unit}" if unit == "" else f"{v:g}{unit}"

    # ------------------------------------------------------------ 行为
    def _set_prompt(self, p):
        self.ed_prompt.setText(p)
        if self.ready:
            self._send_cfg()

    def _pick(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择音频", "", "音频 (*.wav)")
        if p:
            self._set_file(p)

    def _set_file(self, path):
        try:
            self.file = load_wav(path)
        except Exception as e:
            self.lbl_file.setText(f"读取失败：{e}")
            return
        self.file_name = os.path.basename(path)
        self.lbl_file.setText(f"{self.file_name} · {len(self.file) / SR:.0f}s")
        self.rb_file.setChecked(True)

    def _role_string(self):
        if self.chk_auto.isChecked():
            return "masked"
        on = [k for k in ("bass", "drums", "other") if self.chk_role[k].isChecked()]
        return "+".join(on) if on else "masked"

    def _send_cfg(self):
        cfg = {
            "type": "config", "role": self._role_string(), "seed": 42,
            "prompt": [self.ed_prompt.text().strip() or "warm pads"],
            "settings": {"cfg_musiccoca": self.sl_style.value() / 10.0,
                         "cfg_audio": self.sl_audio.value() / 10.0,
                         "cfg_role": self.sl_role.value() / 10.0,
                         "style_levels": int(self.sl_lev.value())},
        }
        try:
            self.ws.send(json.dumps(cfg))
        except Exception:
            pass

    def _toggle(self):
        if self.playing:
            self._stop()
        else:
            threading.Thread(target=self._start, daemon=True).start()

    def _start(self):
        use_mic = self.rb_mic.isChecked()
        if not use_mic and self.file is None:
            self.status = "先选一个 WAV，或改用麦克风"
            return
        self.status = "连接中…"
        try:
            ws = websocket.create_connection(
                f"ws://{self.args.host}:{self.args.port}/v1/music/live?takeover=1", timeout=5)
        except Exception as e:
            self.status = f"连不上：{e}"
            return
        self.ws = ws
        self.ready = False
        threading.Thread(target=self._reader, args=(ws,), daemon=True).start()
        for _ in range(100):
            if self.ready:
                break
            if self.ws is None:
                return
            time.sleep(0.05)
        if not self.ready:
            self.status = "服务端没有就绪"
            return
        self._send_cfg()
        self.stop_flag.clear()
        self.rec = []
        self.playing = True
        self.status = "播放中"
        ws.send(json.dumps({"type": "start"}))
        if use_mic:
            self._start_mic()
        threading.Thread(target=self._send_loop, args=(use_mic,), daemon=True).start()

    def _reader(self, ws):
        try:
            while True:
                try:
                    msg = ws.recv()
                except websocket.WebSocketTimeoutException:
                    # 读超时只是「这一小段没有数据」。服务端编码新提示词时会
                    # 短暂不出帧，5 秒的读超时不该把整个会话掐掉。
                    continue
                if isinstance(msg, str):
                    m = json.loads(msg)
                    t = m.get("type")
                    if t == "ready":
                        self.ready = True
                        self.status = f"{m.get('model', '')} · {m.get('adapter', '')}"
                    elif t == "stats":
                        self.stats = m
                    elif t == "style":
                        # 服务端把提示词编成 12 个风格 token 后回传，用它确认
                        # 提示词真的生效了（没收到就是没生效）。
                        self.style_tokens = m.get("tokens") or []
                    elif t == "error":
                        self.status = m.get("message", "error")
                else:
                    f = np.frombuffer(msg, dtype="<f4").reshape(-1, 2)
                    if len(f) == N:
                        self.player.push(f)
                        self.rec.append(f.copy())
                        if self.player.stream is None and self.player.depth() >= PREBUF:
                            self.player.start()
        except Exception:
            pass
        finally:
            if self.playing:
                self.status = "连接已断开"
                self._stop(from_reader=True)

    def _start_mic(self):
        def cb(indata, frames, _t, _s):
            self.mic_q.append(indata.copy() if frames == N
                              else np.zeros((N, 2), dtype=np.float32))
        self.mic_stream = sd.InputStream(samplerate=SR, channels=2, dtype="float32",
                                         blocksize=N, callback=cb)
        self.mic_stream.start()

    def _send_loop(self, use_mic):
        t0 = time.perf_counter()
        sent = 0
        total = max(1, len(self.file) // N) if self.file is not None else 1
        while not self.stop_flag.is_set():
            due = int((time.perf_counter() - t0) / 0.04) + 1
            while sent < due and not self.stop_flag.is_set():
                if use_mic:
                    f = self.mic_q.popleft() if self.mic_q else np.zeros((N, 2), dtype=np.float32)
                else:
                    o = (sent % total) * N
                    f = self.file[o:o + N]
                    if len(f) < N:
                        f = np.zeros((N, 2), dtype=np.float32)
                self.in_live = bool(f.any())
                try:
                    self.ws.send_binary(np.ascontiguousarray(f, dtype="<f4").tobytes())
                except Exception:
                    return
                sent += 1
            time.sleep(0.004)

    def _stop(self, from_reader=False):
        if not self.playing:
            return
        self.playing = False
        self.stop_flag.set()
        if self.mic_stream is not None:
            try:
                self.mic_stream.stop()
                self.mic_stream.close()
            except Exception:
                pass
            self.mic_stream = None
        self.player.stop()
        if not from_reader and self.ws is not None:
            try:
                self.ws.send(json.dumps({"type": "stop"}))
            except Exception:
                pass
            try:
                self.ws.close()
            except Exception:
                pass
        self.ws = None
        self.ready = False
        self.status = "已停止"
        self.btn.setText("● START")
        self.btn_rec.setEnabled(bool(self.rec))

    def _save_rec(self):
        if not self.rec:
            return
        p, _ = QFileDialog.getSaveFileName(self, "保存录音", "live_native.wav", "WAV (*.wav)")
        if not p:
            return
        x = np.concatenate(self.rec, axis=0)
        pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
        with wave.open(p, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        self.lbl_rec.setText(f"已保存 {len(x) / SR:.1f}s → {p}")

    # ------------------------------------------------------------ 刷新
    def _blink(self, lamp, live):
        """有声就闪（每次刷新翻转一次），没声就灭。不算音量大小。"""
        if not live:
            lamp.set_live(False)
        else:
            lamp.set_live(lamp.isHidden())

    def _tick(self):
        self.lbl_net.setText(self.status)
        t = self.style_tokens
        if t:
            self.lbl_style.setText(f"已生效 · {len(t)} 层 · 前 4 层 {t[:4]}")
        else:
            self.lbl_style.setText("未生效")
        self._blink(self.m_in, self.playing and self.in_live)
        self._blink(self.m_out, self.playing and self.player.live)
        if not self.playing and not self.stats:
            return
        p = self.player
        s = self.stats
        ms = s.get("ms_per_frame", 0.0)
        dec = s.get("decode_ms", 0.0)
        self.st["queue"].setText(f"{p.depth()} 帧")
        self.st["queue"].setStyleSheet(f"color:{GREEN if p.depth() else ORANGE}")
        self.st["ms"].setText(f"{ms:.1f} ms")
        self.st["ms"].setStyleSheet(f"color:{GREEN if ms < 32 else (ORANGE if ms > 40 else FG)}")
        self.st["rtf"].setText(f"{ms / 40:.2f}×")
        self.st["dec"].setText(f"{dec:.1f} ms")
        self.st["dec"].setStyleSheet(f"color:{GREEN if dec < 40 else ORANGE}")
        self.st["under"].setText(str(p.underruns))
        self.st["under"].setStyleSheet(f"color:{GREEN if p.underruns == 0 else ORANGE}")
        self.st["frames"].setText(str(p.played))

    def closeEvent(self, e):
        self._stop()
        super().closeEvent(e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7383)
    ap.add_argument("--file", help="启动时直接载入的 WAV")
    ap.add_argument("--autostart", action="store_true",
                    help="载入文件后立即开始伴奏，不用点 START")
    ap.add_argument("--selftest", type=float, metavar="SECS",
                    help="自检：自动开始伴奏，SECS 秒后把统计写成 JSON 并退出")
    ap.add_argument("--selftest-out", default="selftest.json",
                    help="自检结果写到哪里（默认 selftest.json）")
    a = ap.parse_args()
    app = QApplication(sys.argv)
    w = Win(a)
    w.show()
    if a.autostart or a.selftest:
        QTimer.singleShot(500, w._toggle)
    if a.selftest:
        def finish():
            p, s = w.player, w.stats
            res = {
                "playing": w.playing,
                "status": w.status,
                "played": p.played,
                "underruns": p.underruns,
                "dropped": p.dropped,
                "ms_per_frame": s.get("ms_per_frame", 0.0),
                "decode_ms": s.get("decode_ms", 0.0),
                "style_tokens": len(w.style_tokens or []),
                "queue": p.depth(),
                "out_sr": OUT_SR,
                "out_ch": OUT_CH,
            }
            try:
                with open(a.selftest_out, "w", encoding="utf-8") as f:
                    json.dump(res, f, ensure_ascii=False, indent=2)
            except Exception as e:
                res["write_error"] = str(e)
            w._stop()
            app.exit(0 if (res["playing"] and res["played"] > 0) else 1)

        QTimer.singleShot(int(a.selftest * 1000) + 500, finish)
    sys.exit(app.exec())
