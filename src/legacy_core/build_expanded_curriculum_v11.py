# -*- coding: utf-8 -*-
"""扩展教材 v11：在 v10 基础上再加 12 条 raw 曲、更多本机图片/视频；图像/视频/文本标签仍同源，非独立泛化。"""
import glob, json, os, shutil, subprocess, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BASE = os.path.dirname(ROOT)
V10 = os.path.join(ROOT, "教材", "扩展", "v10"); EXT = os.path.join(ROOT, "教材", "扩展", "v11")
sys.path.insert(0, HERE)
from build_expanded_curriculum_v10 import audio_rich, safe_start, duration

FP = r"G:\Station\tools\ffmpeg\bin\ffprobe.exe"
FF = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"


def img_tokens(path):
    im = Image.open(path).convert("L").resize((8, 8))
    return [min(3, int(float(x) * 4.0)) for x in np.asarray(im, dtype=np.float32).reshape(-1) / 255.0]


def video_tokens(path, start=0.0, frames=4, grid=4):
    raw = subprocess.check_output([FF, "-v", "error", "-ss", str(start), "-i", path, "-vf", f"fps=4,scale={grid}:{grid}",
                                   "-frames:v", str(frames), "-f", "rawvideo", "-pix_fmt", "gray", "-"], timeout=60)
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 255.0; fsz = grid * grid
    if len(a) < fsz: a = np.zeros((frames, fsz), dtype=np.float32)
    else: a = a[:fsz * frames].reshape(-1, fsz)
    toks = []
    for j in range(frames):
        fr = a[j] if j < len(a) else np.zeros(fsz, dtype=np.float32)
        toks += [min(7, int(float(x) * 8.0)) for x in fr]
    return toks


def main():
    os.makedirs(EXT, exist_ok=True)
    music = json.load(open(os.path.join(V10, "music_cards.json"), encoding="utf-8"))["cards"]
    raws = sorted(glob.glob(os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "**", "_raw", "**", "*.wav"), recursive=True))[:12]
    added_m = 0
    for i, p in enumerate(raws):
        if not os.path.exists(p): continue
        try: d = duration(p)
        except Exception: continue
        if d < 35: continue
        title = "raw-" + os.path.basename(os.path.dirname(os.path.dirname(p))) + "-" + os.path.basename(p)[:8]
        for j, (frac, split) in enumerate(((0.10, "train"), (0.40, "train"), (0.70, "dev"))):
            st = max(0.0, min(d * frac, d - 30.5))
            music.append({"id": f"raw30-{i}-{j}", "modality": "music", "title": title, "source": p,
                          "segment_start_s": round(st, 2), "dur_s": 30.0, "tokens": audio_rich(p, st, 30.0), "split": split})
        added_m += 1
    json.dump({"note": "music v11 = v10 + 12 raw tracks (30s, 2 train/1 dev each)", "cards": music},
              open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    image = json.load(open(os.path.join(V10, "image_cards.json"), encoding="utf-8"))["cards"]
    seen = {c["source"] for c in image}; add_i = 0
    for p, title in [(os.path.join(BASE, "imgjob", "input", "letter-0026.png"), "letter-0026"),
                     (os.path.join(BASE, "mc-shader", "Photon-ColdCinema", "docs", "images", "a.png"), "cold-cinema-a")]:
        if os.path.exists(p) and p not in seen:
            image.append({"id": f"img-extra-{add_i}", "modality": "image", "title": title, "kind": "extra",
                          "source": p, "tokens": img_tokens(p), "split": "train"}); add_i += 1
    json.dump({"note": "image v11 = v10 + extra local images", "cards": image},
              open(os.path.join(EXT, "image_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    video = json.load(open(os.path.join(V10, "video_cards.json"), encoding="utf-8"))["cards"]
    seenv = {c["source"] for c in video}; add_v = 0
    for p, split in [(os.path.join(BASE, "ComfyUI", "output", "wan", "wan5b-gguf-cg01_00001_.mp4"), "train"),
                     (os.path.join(BASE, "ComfyUI", "output", "wan", "wan5b-gguf-cg01_00002_.mp4"), "train"),
                     (os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "preview", "vol2-50s-preview.mp4"), "dev")]:
        if os.path.exists(p) and p not in seenv:
            try: d = duration(p)
            except Exception: continue
            st = max(0.0, min(0.2 * d, d - 0.5))
            video.append({"id": f"vid-extra-{add_v}", "modality": "video", "title": os.path.splitext(os.path.basename(p))[0],
                          "source": p, "frames": 4, "segment_start_s": round(st, 2),
                          "tokens": video_tokens(p, st, 4, 4), "split": split}); add_v += 1
    json.dump({"note": "video v11 = v10 + extra local videos", "cards": video},
              open(os.path.join(EXT, "video_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    text = json.load(open(os.path.join(V10, "text_cards.json"), encoding="utf-8"))
    json.dump({"note": "text v11 = v10 (book_analects 300 chunks)", "cards": text["cards"]},
              open(os.path.join(EXT, "text_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cat = {"note": "扩展教材 v11：更多 raw 曲/图片/视频；toy；dev 仍同源非独立泛化",
           "counts": {"music": len(music), "image": len(image), "video": len(video), "text": len(text["cards"])},
           "added": {"raw_music_tracks": added_m, "images": add_i, "videos": add_v},
           "splits": {m: {"train": sum(1 for c in v if c["split"] == "train"), "dev": sum(1 for c in v if c["split"] == "dev")}
                      for m, v in {"music": music, "image": image, "video": video, "text": text["cards"]}.items()}}
    json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(cat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
