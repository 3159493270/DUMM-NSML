# -*- coding: utf-8 -*-
"""E7b：修复视频 token 退化后重跑 12 类文本+图像+音频+视频+memory 实验。"""
import json, os, subprocess, sys
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v90_e7_video_mixed import get9, batch, UnifiedTokenGPT, FFMPEG, VIDEO_FILES, WRITE, QUERY, MW, MK, MV, MQ, LB, VID

OUT = os.path.join(HERE, "v90b_e7b_results.json")


def video_tokens(path):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-vf", "fps=2,scale=8:8", "-frames:v", "4",
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=30)
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(-1, 8, 8, 3) / 255.0
    ids = []
    for j in range(4):
        fr = a[j] if j < len(a) else np.zeros((8, 8, 3), dtype=np.float32)
        gray = float(fr.mean()); blue = float(fr[..., 2].mean())
        gb = min(3, int(gray * 4)); bb = min(3, int(blue * 4))
        ids.append(176 + bb * 4 + gb)
    return ids


def get_protos():
    P = get9()
    return P + [(video_tokens(p), VID) for p in VIDEO_FILES]


def run(P, seed):
    torch.manual_seed(seed); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(2500):
        X, T, Y, pos = batch(P, 32, g, "full")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); out = {}
    for variant in ("full", "corrupt"):
        tg = torch.Generator().manual_seed(999 + (0 if variant == "full" else 1))
        with torch.no_grad():
            X, T, Y, pos = batch(P, 256, tg, variant); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
            out[variant] = round(float((pred == Y).float().mean()), 3)
    return out


def main():
    P = get_protos()
    res = {"note": "E7b fixed video tokens RGB4x4; mixed 12-class toy; not AGI",
           "video_tokens": [p for p, t in P[-3:]], "proto_lens": [len(p) for p, _ in P], "runs": {}}
    for s in (0, 1, 2):
        r = run(P, s); res["runs"][str(s)] = r; print("seed", s, r, flush=True)
    fm = round(sum(r["full"] for r in res["runs"].values()) / 3, 3)
    cm = round(sum(r["corrupt"] for r in res["runs"].values()) / 3, 3)
    res["full_mean"] = fm; res["corrupt_mean"] = cm
    res["passed_prereg"] = bool(fm >= 0.75 and cm <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"video_tokens": res["video_tokens"], "full_mean": fm, "corrupt_mean": cm, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
