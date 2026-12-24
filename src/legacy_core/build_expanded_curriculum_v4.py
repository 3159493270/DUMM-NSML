# -*- coding: utf-8 -*-
"""扩展多模态教材 v4：修复 v3 token 碰撞——音乐 8 档频带；视频 4 帧×4x4 灰度 8 档；图片/文本沿用 v3。
不改冻结题集/留出；同源片段/变换仍非独立泛化。"""
import json, os, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BASE = os.path.dirname(ROOT)
V3 = os.path.join(ROOT, "教材", "扩展", "v3"); EXT = os.path.join(ROOT, "教材", "扩展", "v4")
FF = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"


def audio_tokens8(path, start=5.0, dur=8.0):
    raw = subprocess.check_output([FF, "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                                   "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=60)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < 256: x = np.pad(x, (0, 256 - len(x)))
    spec = np.abs(np.fft.rfft(x)); edges = np.linspace(0, len(spec), 25).astype(int)
    v = np.array([np.max(spec[a:max(a + 1, b)]) for a, b in zip(edges[:-1], edges[1:])], dtype=np.float32)
    v = np.log1p(v * 50.0); v = v / max(1e-8, float(v.max()))
    return [min(7, int(float(x) * 8.0)) for x in v]


def video_spatial8(path, start=0.0, frames=4, grid=4):
    raw = subprocess.check_output([FF, "-v", "error", "-ss", str(start), "-i", path, "-vf", f"fps=1,scale={grid}:{grid}",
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
    music = []
    for x in json.load(open(os.path.join(V3, "music_cards.json"), encoding="utf-8"))["cards"]:
        src = x["source"]; st = x["segment_start_s"]; title = x["title"]
        if not os.path.exists(src): continue
        music.append({"id": x["id"], "modality": "music", "title": title, "source": src, "segment_start_s": st,
                      "dur_s": 8.0, "tokens": audio_tokens8(src, st, 8.0), "split": x["split"]})
    json.dump({"note": "music v4: 24-band 8-level tokens (was 4-level); 48 cards; same tracks/segments", "cards": music},
              open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    image = json.load(open(os.path.join(V3, "image_cards.json"), encoding="utf-8"))
    json.dump({"note": "image v4 = v3 (8x8 grayscale 4-level); same-source transforms caveat", "cards": image["cards"]},
              open(os.path.join(EXT, "image_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    video = []
    for x in json.load(open(os.path.join(V3, "video_cards.json"), encoding="utf-8"))["cards"]:
        src = x["source"]; st = x["segment_start_s"]; title = x["title"]
        if not os.path.exists(src): continue
        video.append({"id": x["id"], "modality": "video", "title": title, "source": src, "segment_start_s": st,
                      "frames": 4, "tokens": video_spatial8(src, st, 4, 4), "split": x["split"]})
    json.dump({"note": "video v4: 4 frames x 4x4 grayscale 8-level = 64 tokens; same videos/segments", "cards": video},
              open(os.path.join(EXT, "video_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    text = json.load(open(os.path.join(V3, "text_cards.json"), encoding="utf-8"))
    json.dump({"note": "text v4 = v3 (book_analects 300 chunks)", "cards": text["cards"]},
              open(os.path.join(EXT, "text_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    cat = {"note": "扩展多模态教材 v4：音乐/视频 token 改 8 档，减少 v3 碰撞；toy；dev 同源非独立泛化",
           "counts": {"music": len(music), "image": len(image["cards"]), "video": len(video), "text": len(text["cards"])},
           "unique_tokens": {"music": len({tuple(c["tokens"]) for c in music}), "video": len({tuple(c["tokens"]) for c in video})},
           "splits": {m: {"train": sum(1 for c in v if c["split"] == "train"), "dev": sum(1 for c in v if c["split"] == "dev")}
                      for m, v in {"music": music, "image": image["cards"], "video": video, "text": text["cards"]}.items()},
           "tokens": {"music": "24 bands x 8 levels", "video": "4 frames x 4x4 gray x 8 levels = 64", "image": "8x8 gray x 4 levels", "text": "char 0..325"},
           "value_tokens": [400, 401, 402, 403, 404, 405, 406, 407]}
    json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(cat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
