# -*- coding: utf-8 -*-
"""诊断：在 v10 56-token 上追加 8 个谱/能量动态 token（共 64），看 fresh probe 音乐最近邻是否改善。"""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); V10 = os.path.join(ROOT, "教材", "扩展", "v10")
FF = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"
sys.path.insert(0, HERE)
from build_expanded_curriculum_v9 import audio_rich


def extra(path, start, dur=30.0):
    raw = subprocess.check_output([FF, "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                                   "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=60)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < 4096: x = np.pad(x, (0, 4096 - len(x)))
    rmss = []; zcrs = []; flats = []; flux = []; prev = None
    for i in range(0, max(1, len(x) - 2048), 2048):
        fr = x[i:i + 4096]
        if len(fr) < 4096: fr = np.pad(fr, (0, 4096 - len(fr)))
        spec = np.abs(np.fft.rfft(fr)) + 1e-8
        mag = spec; freqs = np.arange(len(spec), dtype=np.float32)
        flux.append(float(np.mean(np.abs(spec - prev)) / (np.mean(spec) + 1e-8)) if prev is not None else 0.0); prev = spec
        flats.append(float(np.exp(np.mean(np.log(mag))) / mag.mean()))
        zcrs.append(float(np.mean(np.abs(np.diff(np.sign(fr))) / 2)))
        rmss.append(float(np.sqrt(np.mean(fr ** 2))))
    rms = np.array(rmss); fl = np.array(flats); zc = np.array(zcrs); fx = np.array(flux)
    med = float(np.median(rms)) if len(rms) else 0.0
    lowfrac = float(np.mean(rms < 0.3 * med)) if med > 0 else 0.0
    q = lambda v, hi: min(7, max(0, int(float(v) / hi * 8.0)))
    return [q(np.mean(rms), 0.5), q(np.std(rms), 0.5), q(np.mean(zc), 0.5), q(np.std(zc), 0.5),
            q(np.mean(fl), 1.0), q(np.std(fl), 1.0), q(np.mean(fx), 2.0), q(lowfrac, 1.0)]


music = [c for c in json.load(open(os.path.join(V10, "music_cards.json"), encoding="utf-8"))["cards"] if c["split"] == "train"]
fresh = [c for c in json.load(open(os.path.join(V10, "probe_cards_v2.json"), encoding="utf-8"))["cards"] if c["modality"] == "music"]
tr = []
for c in music:
    c2 = dict(c); c2["tokens"] = list(c["tokens"]) + extra(c["source"], c["segment_start_s"], c.get("dur_s", 30.0)); tr.append(c2)
ok = 0
for p in fresh:
    tok = list(p["tokens"]) + extra(p["source"], p["segment_start_s"], p.get("dur_s", 30.0))
    best = min(tr, key=lambda c: sum(x != y for x, y in zip(tok, c["tokens"])))
    ok += int(best["title"] == p["title"])
    print(p["id"], p["title"], "->", best["title"])
print("64-token 1-NN fresh music accuracy", round(ok / len(fresh), 3), ok, "/", len(fresh))
