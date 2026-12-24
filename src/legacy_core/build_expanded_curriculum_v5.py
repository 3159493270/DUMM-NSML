# -*- coding: utf-8 -*-
"""扩展多模态教材 v5：修复 v4 的越界切片（sax 194s/209s 却切 245/275s；短视频 1–15s 却切 15/20s → 全 0 碰撞）。
按 ffprobe 时长取相对位置；8 档 token；不改冻结题集/留出。"""
import json, os, subprocess, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BASE = os.path.dirname(ROOT)
V4 = os.path.join(ROOT, "教材", "扩展", "v4"); EXT = os.path.join(ROOT, "教材", "扩展", "v5")
FF = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"; FP = r"G:\Station\tools\ffmpeg\bin\ffprobe.exe"
sys.path.insert(0, HERE)
from build_expanded_curriculum_v4 import audio_tokens8


def duration(p):
    out = subprocess.check_output([FP, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], timeout=30)
    if isinstance(out, bytes): out = out.decode("utf-8", "ignore")
    return float(str(out).strip().splitlines()[0])


def video_spatial8(path, start=0.0, frames=4, grid=4):
    raw = subprocess.check_output([FF, "-v", "error", "-ss", str(start), "-i", path, "-vf", f"fps=4,scale={grid}:{grid}",
                                   "-frames:v", str(frames), "-f", "rawvideo", "-pix_fmt", "gray", "-"], timeout=60)
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 255.0; fsz = grid * grid
    if len(a) < fsz:
        a = np.zeros((frames, fsz), dtype=np.float32)
    else:
        a = a[:fsz * frames].reshape(-1, fsz)
    toks = []
    for j in range(frames):
        fr = a[j] if j < len(a) else np.zeros(fsz, dtype=np.float32)
        toks += [min(7, int(float(x) * 8.0)) for x in fr]
    return toks


def main():
    os.makedirs(EXT, exist_ok=True)
    music = []
    # 训练 5 / dev 3 / probe 2 段，全部取时长比例，避免越界
    srcs = sorted({(c["source"], c["title"]) for c in json.load(open(os.path.join(V4, "music_cards.json"), encoding="utf-8"))["cards"]})
    probes = []
    for i, (src, title) in enumerate(srcs):
        if not os.path.exists(src): continue
        dur = duration(src)
        for j, frac in enumerate((0.05, 0.17, 0.29, 0.41, 0.53)):
            music.append({"id": f"mus-{i}-{j}", "modality": "music", "title": title, "source": src,
                          "segment_frac": frac, "segment_start_s": round(dur * frac, 2), "dur_s": 8.0,
                          "tokens": audio_tokens8(src, dur * frac, 8.0), "split": "train"})
        for j, frac in enumerate((0.65, 0.77, 0.89)):
            music.append({"id": f"mus-{i}-{j+5}", "modality": "music", "title": title, "source": src,
                          "segment_frac": frac, "segment_start_s": round(dur * frac, 2), "dur_s": 8.0,
                          "tokens": audio_tokens8(src, dur * frac, 8.0), "split": "dev"})
        for j, frac in enumerate((0.59, 0.71)):
            probes.append({"id": f"probe-mus-{i}-{j}", "modality": "music", "title": title, "source": src,
                           "segment_frac": frac, "segment_start_s": round(dur * frac, 2), "dur_s": 8.0,
                           "tokens": audio_tokens8(src, dur * frac, 8.0), "split": "probe"})
    json.dump({"note": "music v5: 5 train/3 dev/2 probe relative segments inside duration; same-track segments; not independent",
               "cards": music}, open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    image = json.load(open(os.path.join(V4, "image_cards.json"), encoding="utf-8"))
    json.dump({"note": "image v5 = v4 (same-source transforms caveat)", "cards": image["cards"]},
              open(os.path.join(EXT, "image_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # 线稿 rot270 probe
    sk = json.load(open(os.path.join(ROOT, "教材", "sketches", "sketches.json"), encoding="utf-8"))
    for i, s in enumerate(sk["sketches"]):
        p = os.path.join(ROOT, "教材", "sketches", s["file"])
        im = Image.open(p).transpose(Image.ROTATE_270).convert("L").resize((8, 8))
        toks = [min(3, int(float(x) * 4.0)) for x in np.asarray(im, dtype=np.float32).reshape(-1) / 255.0]
        probes.append({"id": f"probe-img-{i}", "modality": "image", "title": s["label"], "source": p,
                       "kind": "sketch_rot270", "tokens": toks, "split": "probe"})

    video = []
    vsrcs = sorted({(c["source"], c["title"]) for c in json.load(open(os.path.join(V4, "video_cards.json"), encoding="utf-8"))["cards"]})
    for i, (src, title) in enumerate(vsrcs):
        if not os.path.exists(src): continue
        dur = duration(src)
        for j, frac in enumerate((0.10, 0.40)):
            video.append({"id": f"vid-{i}-{j}", "modality": "video", "title": title, "source": src,
                          "segment_frac": frac, "segment_start_s": round(dur * frac, 2), "frames": 4,
                          "tokens": video_spatial8(src, dur * frac, 4, 4), "split": "train"})
        video.append({"id": f"vid-{i}-2", "modality": "video", "title": title, "source": src,
                      "segment_frac": 0.70, "segment_start_s": round(dur * 0.70, 2), "frames": 4,
                      "tokens": video_spatial8(src, dur * 0.70, 4, 4), "split": "dev"})
        for j, frac in enumerate((0.50, 0.60)):
            probes.append({"id": f"probe-vid-{i}-{j}", "modality": "video", "title": title, "source": src,
                           "segment_frac": frac, "segment_start_s": round(dur * frac, 2), "frames": 4,
                           "tokens": video_spatial8(src, dur * frac, 4, 4), "split": "probe"})
    json.dump({"note": "video v5: 2 train/1 dev/2 probe relative segments inside duration; same-video segments; not independent",
               "cards": video}, open(os.path.join(EXT, "video_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    text = json.load(open(os.path.join(V4, "text_cards.json"), encoding="utf-8"))
    json.dump({"note": "text v5 = v4 (book_analects 300 chunks)", "cards": text["cards"]},
              open(os.path.join(EXT, "text_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    json.dump({"note": "L1MM probe cards v5: relative-safe new segments + rot270; dynamic correction only; not final test; same-source caveat",
               "counts": {"music": sum(1 for p in probes if p["modality"] == "music"), "image": sum(1 for p in probes if p["modality"] == "image"),
                          "video": sum(1 for p in probes if p["modality"] == "video")}, "cards": probes},
              open(os.path.join(EXT, "probe_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    cat = {"note": "扩展多模态教材 v5（修复越界切片；8 档 token；toy；dev 同源非独立泛化）",
           "counts": {"music": len(music), "image": len(image["cards"]), "video": len(video), "text": len(text["cards"])},
           "unique_tokens": {"music": len({tuple(c["tokens"]) for c in music}), "video": len({tuple(c["tokens"]) for c in video}),
                             "image": len({tuple(c["tokens"]) for c in image["cards"]})},
           "zero_token_cards": {"music": sum(all(t == 0 for t in c["tokens"]) for c in music),
                                "video": sum(all(t == 0 for t in c["tokens"]) for c in video)},
           "splits": {m: {"train": sum(1 for c in v if c["split"] == "train"), "dev": sum(1 for c in v if c["split"] == "dev")}
                      for m, v in {"music": music, "image": image["cards"], "video": video, "text": text["cards"]}.items()},
           "probe_counts": {"music": sum(1 for p in probes if p["modality"] == "music"), "image": 8, "video": sum(1 for p in probes if p["modality"] == "video")}}
    json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(cat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
