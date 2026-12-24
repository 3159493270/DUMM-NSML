# -*- coding: utf-8 -*-
"""扩展教材 v10：音乐片段改 30s（audio_rich 56 token；片段起点按 ffprobe 时长安全截断）；
图像/视频/文本沿用 v9；音乐 probe 重建；不改冻结题集/留出。"""
import json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
V9 = os.path.join(ROOT, "教材", "扩展", "v9"); EXT = os.path.join(ROOT, "教材", "扩展", "v10")
FP = r"G:\Station\tools\ffmpeg\bin\ffprobe.exe"
sys.path.insert(0, HERE)
from build_expanded_curriculum_v9 import audio_rich


def duration(p):
    out = subprocess.check_output([FP, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], timeout=30)
    if isinstance(out, bytes): out = out.decode("utf-8", "ignore")
    return float(str(out).strip().splitlines()[0])


def safe_start(p, st, dur=30.0):
    d = duration(p)
    return max(0.0, min(float(st), max(0.0, d - dur - 0.1)))


def main():
    os.makedirs(EXT, exist_ok=True)
    music = []
    for c in json.load(open(os.path.join(V9, "music_cards.json"), encoding="utf-8"))["cards"]:
        if not os.path.exists(c["source"]): continue
        st = safe_start(c["source"], c.get("segment_start_s", 5.0), 30.0)
        d = dict(c); d["segment_start_s"] = round(st, 2); d["dur_s"] = 30.0
        d["tokens"] = audio_rich(c["source"], st, 30.0); music.append(d)
    json.dump({"note": "music v10: 30s snippets, 56-token rich features; safe starts; same tracks/splits",
               "cards": music}, open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    probes = json.load(open(os.path.join(V9, "probe_cards.json"), encoding="utf-8"))["cards"]
    newp = []
    for p in probes:
        q = dict(p)
        if p["modality"] == "music":
            st = safe_start(p["source"], p.get("segment_start_s", 5.0), 30.0)
            q["segment_start_s"] = round(st, 2); q["dur_s"] = 30.0
            q["tokens"] = audio_rich(p["source"], st, 30.0)
        newp.append(q)
    json.dump({"note": "probe v10: music 30s rich; image/video from v9",
               "counts": {"music": sum(1 for p in newp if p["modality"] == "music"), "image": sum(1 for p in newp if p["modality"] == "image"),
                          "video": sum(1 for p in newp if p["modality"] == "video")}, "cards": newp},
              open(os.path.join(EXT, "probe_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for n in ("image_cards.json", "video_cards.json", "text_cards.json"):
        shutil.copyfile(os.path.join(V9, n), os.path.join(EXT, n))
    tr = [c for c in music if c["split"] == "train"]; same = nprobe = 0
    for p in newp:
        if p["modality"] != "music": continue
        nprobe += 1
        best = min(tr, key=lambda c: sum(x != y for x, y in zip(p["tokens"], c["tokens"])))
        if best["title"] == p["title"]: same += 1
    cat = {"note": "扩展教材 v10：音乐 30s 56-token；toy；dev/probe 同源非独立泛化",
           "counts": {"music": len(music), "image": 38, "video": 24, "text": 300},
           "music_unique_tokens": len({tuple(c["tokens"]) for c in music}),
           "music_probe_nearest_same": round(same / max(1, nprobe), 3), "music_probe_n": nprobe,
           "music_zero": sum(all(t == 0 for t in c["tokens"]) for c in music)}
    json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(cat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
