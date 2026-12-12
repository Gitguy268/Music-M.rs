#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Music-M 安装器：打包成独立 exe（带图标），解压权重、校验、建桌面快捷方式。

不用任何 .bat / .ps1 文件：解压用 Python 的 zipfile，快捷方式用 COM（WScript.Shell）。
所有路径都从 exe 自己所在的目录推导，不写死盘符、用户名或下载地址。
"""
import os
import queue
import shutil
import sys
import threading
import tkinter as tk
import zipfile
from tkinter import ttk

HERE = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) \
    else os.path.dirname(os.path.abspath(__file__))
if not os.path.isfile(os.path.join(HERE, "music-m.exe")):
    _up = os.path.dirname(HERE)
    if os.path.isfile(os.path.join(_up, "music-m.exe")):
        HERE = _up
MODELS = os.path.join(HERE, "models", "Music-M.rs")
REPO = "https://github.com/superalp1985/Music-M.rs"
PARTS = ["Music-M-weights-A.zip", "Music-M-weights-B.zip", "Music-M-weights-C.zip"]
REQUIRED = [
    "q8/config.json",
    "q8/model.safetensors.index.json",
    "q8/model-00001-of-00006.safetensors",
    "q8/model-00002-of-00006.safetensors",
    "q8/model-00003-of-00006.safetensors",
    "q8/model-00004-of-00006.safetensors",
    "q8/model-00005-of-00006.safetensors",
    "q8/model-00006-of-00006.safetensors",
    "spectrostream/codec.safetensors",
    "musiccoca/audio_preprocessor.tflite",
    "musiccoca/mapper.tflite",
    "musiccoca/music_encoder.tflite",
    "musiccoca/pretrained_vector_quantizer.tflite",
    "musiccoca/spm.model",
    "musiccoca/text_encoder.tflite",
]

q = queue.Queue()


def log(msg):
    q.put(msg)


def desktop_dir():
    try:
        import ctypes
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        # CSIDL_DESKTOPDIRECTORY = 0x0010, SHGFP_TYPE_CURRENT = 0
        ctypes.windll.shell32.SHGetFolderPathW(None, 0x0010, None, 0, buf)
        if buf.value:
            return buf.value
    except Exception:
        pass
    return os.path.join(os.path.expanduser("~"), "Desktop")


def launcher_path():
    for cand in (os.path.join(HERE, "Music-M Live.exe"),
                 os.path.join(HERE, "Music-M Live", "Music-M Live.exe")):
        if os.path.isfile(cand):
            return cand
    return os.path.join(HERE, "Music-M Live.exe")


def make_shortcuts():
    import win32com.client
    desk = desktop_dir()
    os.makedirs(desk, exist_ok=True)
    shell = win32com.client.Dispatch("WScript.Shell")

    lnk = shell.CreateShortcut(os.path.join(desk, "Music-M Live.lnk"))
    lnk.TargetPath = launcher_path()
    lnk.WorkingDirectory = HERE
    lnk.IconLocation = os.path.join(HERE, "icon.ico") + ",0"
    lnk.Description = "Music-M real-time accompaniment"
    lnk.Save()

    with open(os.path.join(desk, "Music-M GitHub.url"), "w", encoding="ascii") as f:
        f.write("[InternetShortcut]\r\nURL=" + REPO + "\r\n")
    return desk


def work():
    try:
        missing = [p for p in PARTS if not os.path.isfile(os.path.join(HERE, p))]
        if missing:
            log("缺少模型权重分卷：")
            for m in missing:
                log("  " + m)
            log("")
            log("请把 Release 页面上的全部文件下载到本目录，再运行一次安装器。")
            log("Release 页面：" + REPO + "/releases/latest")
            q.put(("done", 1))
            return

        os.makedirs(MODELS, exist_ok=True)
        for p in PARTS:
            path = os.path.join(HERE, p)
            log("解压 " + p + " …")
            with zipfile.ZipFile(path) as z:
                total = len(z.infolist())
                for i, info in enumerate(z.infolist(), 1):
                    z.extract(info, MODELS)
                    q.put(("progress", (i, total)))
            log("  完成")

        log("")
        log("校验模型文件 …")
        bad = [r for r in REQUIRED
               if not os.path.isfile(os.path.join(MODELS, r.replace("/", os.sep)))]
        if bad:
            log("权重不完整，缺少：")
            for b in bad:
                log("  " + b)
            log("请删除 models 目录后重新运行安装器。")
            q.put(("done", 1))
            return
        log("  15 个文件全部就绪")

        log("")
        log("创建桌面快捷方式 …")
        try:
            desk = make_shortcuts()
            log("  " + os.path.join(desk, "Music-M Live.lnk"))
            log("  " + os.path.join(desk, "Music-M GitHub.url"))
        except Exception as e:
            log("  快捷方式创建失败：" + str(e))
            log("  可以直接双击 " + launcher_path() + " 启动。")

        log("")
        log("安装完成。")
        log("启动：双击 " + launcher_path() + "，或桌面上的 Music-M Live")
        q.put(("done", 0))
    except Exception as e:
        log("安装出错：" + repr(e))
        q.put(("done", 1))


def main():
    root = tk.Tk()
    root.title("Music-M 安装")
    root.geometry("640x420")
    ico = os.path.join(HERE, "icon.ico")
    if os.path.isfile(ico):
        try:
            root.iconbitmap(ico)
        except Exception:
            pass
    frm = ttk.Frame(root, padding=12)
    frm.pack(fill="both", expand=True)
    ttk.Label(frm, text="Music-M 一键安装", font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w")
    ttk.Label(frm, text=HERE, foreground="#666").pack(anchor="w", pady=(0, 8))
    bar = ttk.Progressbar(frm, mode="determinate", maximum=100)
    bar.pack(fill="x", pady=(0, 8))
    txt = tk.Text(frm, height=16, wrap="word")
    txt.pack(fill="both", expand=True)
    btn = ttk.Button(frm, text="关闭", command=root.destroy, state="disabled")
    btn.pack(anchor="e", pady=(8, 0))

    def pump():
        try:
            while True:
                item = q.get_nowait()
                if isinstance(item, tuple):
                    kind, val = item
                    if kind == "progress":
                        i, total = val
                        bar["value"] = int(i * 100 / max(total, 1))
                    else:
                        btn["state"] = "normal"
                        if val == 0:
                            bar["value"] = 100
                else:
                    txt.insert("end", item + "\n")
                    txt.see("end")
        except queue.Empty:
            pass
        root.after(100, pump)

    threading.Thread(target=work, daemon=True).start()
    root.after(100, pump)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
