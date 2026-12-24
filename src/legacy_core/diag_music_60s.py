# -*- coding: utf-8 -*-
"""诊断：音乐片段 60s 时 token 最近邻标签率。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); V9 = os.path.join(ROOT, "教材", "扩展", "v9")
sys.path.insert(0, HERE)
from build_expanded_curriculum_v9 import audio_rich

music = json.load(open(os.path.join(V9, "music_cards.json"), encoding="utf-8"))["cards"]
probes = json.load(open(os.path.join(V9, "probe_cards.json"), encoding="utf-8"))["cards"]
for dur in (45.0, 60.0):
    tr = []
    for c in music:
        if c["split"] == "train":
            d = dict(c); d["tokens"] = audio_rich(c["source"], c["segment_start_s"], dur); tr.append(d)
    same = n = 0
    for p in probes:
        if p["modality"] != "music": continue
        tok = audio_rich(p["source"], p["segment_start_s"], dur)
        best = min(tr, key=lambda c: sum(x != y for x, y in zip(tok, c["tokens"])))
        same += int(best["title"] == p["title"]); n += 1
    print("dur", dur, "music_probe_nearest_same", round(same / n, 3), flush=True)
