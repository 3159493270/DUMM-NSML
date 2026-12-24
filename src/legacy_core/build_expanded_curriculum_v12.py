# -*- coding: utf-8 -*-
"""扩展教材 v12：v10 + 同一批 6 条音乐轨各加 4 个新 30s 训练段（更密覆盖）；
试图提升 fresh probe_v2（新片段）泛化；图像/视频/文本/probe 沿用 v10。"""
import json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); V10 = os.path.join(ROOT, "教材", "扩展", "v10"); EXT = os.path.join(ROOT, "教材", "扩展", "v12")
sys.path.insert(0, HERE)
from build_expanded_curriculum_v9 import audio_rich
from build_expanded_curriculum_v10 import safe_start, duration

os.makedirs(EXT, exist_ok=True)
music = json.load(open(os.path.join(V10, "music_cards.json"), encoding="utf-8"))["cards"]
by_title = {}
for c in music:
    by_title.setdefault(c["title"], []).append(c)
fracs = [0.10, 0.30, 0.50, 0.70]
added = 0
for title, cards in by_title.items():
    src = cards[0]["source"]; d = duration(src)
    for j, fr in enumerate(fracs):
        st = max(0.0, min(d * fr, d - 30.5))
        music.append({"id": f"extra-{title}-{j}", "modality": "music", "title": title, "source": src,
                      "segment_start_s": round(st, 2), "dur_s": 30.0, "tokens": audio_rich(src, st, 30.0), "split": "train"})
        added += 1
json.dump({"note": "music v12 = v10 + 24 new 30s segments from the same 6 tracks (train only); denser same-source coverage",
           "cards": music}, open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for n in ("image_cards.json", "video_cards.json", "text_cards.json", "probe_cards.json", "probe_cards_v2.json"):
    shutil.copyfile(os.path.join(V10, n), os.path.join(EXT, n))
cat = {"note": "扩展教材 v12：v10 + 同轨新增 24 个 30s 训练段；同源，非独立泛化",
       "counts": {"music": len(music), "image": 40, "video": 26, "text": 300},
       "splits": {"train": sum(1 for c in music if c["split"] == "train"), "dev": sum(1 for c in music if c["split"] == "dev")},
       "added_music_segments": added}
json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(cat, ensure_ascii=False, indent=1))
