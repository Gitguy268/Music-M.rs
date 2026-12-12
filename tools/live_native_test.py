#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原生客户端自测：真的把窗口开出来（可见），自动播 15 秒并打印指标。

用旺财自带的 Python 跑：
  "C:/Users/王秉钦/AppData/Local/Programs/WangcaiTranslator/python/python.exe" \
      tools/live_native_test.py --file D:/mrt3/build/acapella48.wav --secs 15
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

import live_native as L

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=7383)
ap.add_argument("--file", required=True)
ap.add_argument("--secs", type=int, default=15)
a = ap.parse_args()

app = QApplication(sys.argv)
win = L.Win(a)
win.show()
win._set_file(a.file)

samples = []


def poll():
    p = win.player
    s = win.stats
    samples.append({
        "t": round(time.perf_counter() - t0, 1),
        "status": win.status,
        "queue": p.depth(),
        "played": p.played,
        "under": p.underruns,
        "dropped": p.dropped,
        "ms": round(s.get("ms_per_frame", 0.0), 1),
        "dec": round(s.get("decode_ms", 0.0), 1),
        "rec_frames": len(win.rec),
    })


t0 = time.perf_counter()
win._toggle()                      # 等价于点 START
tm = QTimer()
tm.timeout.connect(poll)
tm.start(1000)

state = {"done": False}


def finish():
    state["done"] = True


QTimer.singleShot(a.secs * 1000, finish)
while not state["done"]:
    app.processEvents()
    time.sleep(0.02)

tm.stop()
print(f"{'t':>5} {'queue':>6} {'played':>7} {'under':>6} {'drop':>5} {'ms':>6} {'dec':>6}  status")
for s in samples:
    print(f"{s['t']:>5} {s['queue']:>6} {s['played']:>7} {s['under']:>6} {s['dropped']:>5} "
          f"{s['ms']:>6} {s['dec']:>6}  {s['status']}")

last = samples[-1] if samples else {}
print("\nfinal:", last)
if last:
    fps = last["played"] / a.secs
    print(f"played {last['played']} frames in {a.secs}s = {fps * 40:.0f}% of realtime")
    print(f"underruns {last['under']}, dropped {last['dropped']}, recorded {last['rec_frames']} frames")

win._stop()
win.close()
sys.exit(0)
