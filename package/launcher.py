#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Music-M Live 启动器：打包成独立 exe（带图标），一条命令起服务 + 客户端。

所有路径都从 exe 自己所在的目录推导，不写死盘符、用户名或下载地址。
已经有一个服务在 7383 上跑时不会重复起服务。
"""
import http.client
import os
import socket
import subprocess
import sys
import time

PORT = 7383
HERE = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) \
    else os.path.dirname(os.path.abspath(__file__))


def say(text):
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "Music-M Live", 0x10)
    except Exception:
        sys.stderr.write(text + "\n")


def serving():
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1)
        c.request("GET", "/")
        r = c.getresponse()
        r.read()
        c.close()
        return r.status == 200
    except (OSError, http.client.HTTPException):
        return False


def main():
    exe = os.path.join(HERE, "music-m.exe")
    client = os.path.join(HERE, "client", "live_native.exe")
    model = os.environ.get("MODEL_DIR") or os.path.join(HERE, "models", "Music-M.rs")

    if not os.path.isfile(exe):
        say("找不到 music-m.exe：\n%s\n\n请先运行 install.bat。" % exe)
        return 1
    if not os.path.isfile(os.path.join(model, "q8", "model.safetensors.index.json")):
        say("没有找到模型权重：\n%s\n\n请先运行 install.bat。" % model)
        return 1
    if not os.path.isfile(client):
        say("找不到客户端：\n%s\n\n请先运行 install.bat。" % client)
        return 1

    if not serving():
        env = dict(os.environ, MUSIC_M_DECODE_HALF="0", MUSIC_M_TRACE="1")
        subprocess.Popen(
            [exe, "serve", "--model", model, "--quant", "q8", "--port", str(PORT)],
            cwd=HERE, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
        for _ in range(240):
            if serving():
                break
            time.sleep(0.5)
        else:
            say("服务 120 秒内没有起来，请看服务窗口里的报错。")
            return 1

    args = [client]
    if len(sys.argv) > 1:
        args += ["--file", sys.argv[1]]
    subprocess.Popen(args, cwd=HERE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
