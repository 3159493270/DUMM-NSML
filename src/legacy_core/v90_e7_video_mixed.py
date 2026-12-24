# -*- coding: utf-8 -*-
"""E7：文本+图像+音频+视频+memory token 同序列 12 类（toy；非完整 E3/AGI）。"""
import json, os, subprocess, sys
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import get_protos as get9

OUT = os.path.join(HERE, "v90_e7_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; LB = 228
TEXT, IMG, AUD, VID = 1, 2, 3, 8
FFMPEG = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"
VIDEO_FILES = [os.path.join(os.path.dirname(ROOT), "_ref", "boot-src", "assets", "videos", f"{i}.mp4") for i in (1, 2, 3)]


def video_tokens(path):
    if not os.path.exists(path):
        return [176, 180, 184, 188]
    cmd = [FFMPEG, "-v", "error", "-i", path, "-vf", "fps=2,scale=8:8", "-frames:v", "4",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.check_output(cmd, timeout=30)
    frames = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 255.0
    fsz = 64; ids = []
    for j in range(4):
        fr = frames[j * fsz:(j + 1) * fsz]
        if len(fr) < fsz: fr = np.pad(fr, (0, fsz - len(fr)))
        mean = float(fr.mean()); std = float(fr.std())
        mb = min(1, int(mean * 2)); sb = min(1, int(std * 2))
        ids.append(176 + j * 4 + mb * 2 + sb)
    return ids


def get_protos():
    P = get9()  # 9: text 3, image 3, audio 3 (12-band)
    vids = [(video_tokens(p), VID) for p in VIDEO_FILES]
    return P + vids


def make_ep(P, gen, variant):
    C = len(P); mapping = torch.randperm(C, generator=gen).tolist(); c = int(torch.randint(0, C, (1,), generator=gen))
    ids = [WRITE]; ty = [MW]
    vals = torch.randperm(C, generator=gen).tolist() if variant == "corrupt" else mapping
    for j, (p, pt) in enumerate(P):
        ids += list(p); ty += [MK] * len(p); ids.append(LB + vals[j]); ty.append(MV)
    ids += [QUERY] + list(P[c][0]); ty += [MQ] + [MQ] * len(P[c][0])
    return ids, ty, LB + mapping[c]


def batch(P, n, gen, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        a, b, y = make_ep(P, gen, variant); xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def run(P, variant_train, seed):
    torch.manual_seed(seed); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(2500):
        X, T, Y, pos = batch(P, 32, g, variant_train)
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
    res = {"note": "E7 text+image+audio+video+memory tokens mixed 12-class toy; not AGI", "proto_lens": [len(p) for p, _ in P], "runs": {}}
    for s in (0, 1, 2):
        r = run(P, "full", s); res["runs"][str(s)] = r; print("seed", s, r, flush=True)
    fm = round(sum(r["full"] for r in res["runs"].values()) / 3, 3)
    cm = round(sum(r["corrupt"] for r in res["runs"].values()) / 3, 3)
    res["full_mean"] = fm; res["corrupt_mean"] = cm
    res["passed_prereg"] = bool(fm >= 0.75 and cm <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"full_mean": fm, "corrupt_mean": cm, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
