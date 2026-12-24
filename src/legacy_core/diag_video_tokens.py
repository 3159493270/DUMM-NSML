# -*- coding: utf-8 -*-
"""诊断 E7 视频 token：打印三个视频的 4 帧 RGB 均值与 2x2 象限灰度。"""
import os, subprocess
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FF = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"
for i in (1, 2, 3):
    p = os.path.join(os.path.dirname(ROOT), "_ref", "boot-src", "assets", "videos", f"{i}.mp4")
    raw = subprocess.check_output([FF, "-v", "error", "-i", p, "-vf", "fps=2,scale=8:8", "-frames:v", "4",
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(-1, 8, 8, 3) / 255.0
    print("video", i, "frames", len(a))
    for j in range(min(4, len(a))):
        f = a[j]; g = f.mean(-1)
        q = [round(float(x), 2) for x in (g[:4, :4].mean(), g[:4, 4:].mean(), g[4:, :4].mean(), g[4:, 4:].mean())]
        print(" frame", j, "rgb", [round(float(f[..., c].mean()), 2) for c in range(3)], "gray_std", round(float(g.std()), 2), "quad", q)
