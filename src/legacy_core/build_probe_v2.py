# -*- coding: utf-8 -*-
"""新 probe_v2：不用于教学/纠错的新问法——同源素材的新时间段/新翻转；
音乐 30s 新起点、图片 8x8 翻转、视频新起点；标题同 v10 probe；测试“纠错后对新问法的泛化”。"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); V10 = os.path.join(ROOT, "教材", "扩展", "v10")
sys.path.insert(0, HERE)
from build_expanded_curriculum_v9 import audio_rich
from build_expanded_curriculum_v10 import safe_start, duration
from build_expanded_curriculum_v11 import video_tokens

probes = json.load(open(os.path.join(V10, "probe_cards.json"), encoding="utf-8"))["cards"]
out = []
for p in probes:
    q = dict(p)
    if p["modality"] == "music":
        st = safe_start(p["source"], float(p.get("segment_start_s", 5.0)) + 120.0, 30.0)
        q["segment_start_s"] = round(st, 2); q["dur_s"] = 30.0
        q["tokens"] = audio_rich(p["source"], st, 30.0)
    elif p["modality"] == "image":
        a = np.array(p["tokens"], dtype=np.int32).reshape(8, 8)
        q["tokens"] = np.fliplr(a).reshape(-1).tolist()  # 水平翻转
    elif p["modality"] == "video":
        d = duration(p["source"])
        st = max(0.0, min(float(p.get("segment_start_s", 0.0)) + 2.0, d - 0.6))
        q["segment_start_s"] = round(st, 2)
        q["tokens"] = video_tokens(p["source"], st, 4, 4)
    q["id"] = p["id"] + "-v2"
    out.append(q)
json.dump({"note": "probe_v2 新问法（未用于教学/纠错）：音乐新 30s 段、图片水平翻转、视频新起点；标题同 v10 probe；同源非独立泛化",
           "counts": {"music": sum(1 for x in out if x["modality"] == "music"), "image": sum(1 for x in out if x["modality"] == "image"),
                      "video": sum(1 for x in out if x["modality"] == "video")}, "cards": out},
          open(os.path.join(V10, "probe_cards_v2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({"n": len(out), "mods": {m: sum(1 for x in out if x["modality"] == m) for m in ("music", "image", "video")}}, ensure_ascii=False))
