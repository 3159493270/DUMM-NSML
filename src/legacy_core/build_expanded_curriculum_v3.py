# -*- coding: utf-8 -*-
"""扩展多模态教材 v3：更多音乐片段 + 图片变换（同图变换 dev）+ 视频分段 + 长文本。
不碰冻结题集/留出；同图/同视频/同曲 dev 不是独立泛化，catalog 明确标注。"""
import glob, json, os, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BASE = os.path.dirname(ROOT)
EXT = os.path.join(ROOT, "教材", "扩展", "v3"); FFMPEG = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"


def audio_tokens(path, start=5.0, dur=8.0):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                                   "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=60)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < 256: x = np.pad(x, (0, 256 - len(x)))
    spec = np.abs(np.fft.rfft(x)); edges = np.linspace(0, len(spec), 25).astype(int)
    v = np.array([np.max(spec[a:max(a + 1, b)]) for a, b in zip(edges[:-1], edges[1:])], dtype=np.float32)
    v = np.log1p(v * 50.0); v = v / max(1e-8, float(v.max()))
    return [min(3, int(float(x) * 4.0)) for x in v]


def img_tokens(im):
    im = im.convert("L").resize((8, 8))
    return [min(3, int(float(x) * 4.0)) for x in np.asarray(im, dtype=np.float32).reshape(-1) / 255.0]


def image_tokens(path, tf="orig"):
    im = Image.open(path)
    if tf == "flip": im = im.transpose(Image.FLIP_LEFT_RIGHT)
    elif tf == "rot90": im = im.transpose(Image.ROTATE_90)
    elif tf == "rot180": im = im.transpose(Image.ROTATE_180)
    return img_tokens(im)


def video_tokens(path, frames=6, start=0.0):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-ss", str(start), "-i", path, "-vf", "fps=1,scale=8:8",
                                   "-frames:v", str(frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=60)
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32); fsz = 8 * 8 * 3
    if len(a) < fsz:
        a = np.zeros((frames, 8, 8, 3), dtype=np.float32)
    else:
        a = a[:fsz * frames].reshape(-1, 8, 8, 3)
    toks = []
    for j in range(frames):
        fr = a[j] if j < len(a) else np.zeros((8, 8, 3), dtype=np.float32)
        for c in range(3): toks.append(min(3, int(float(fr[..., c].mean()) / 255.0 * 4.0)))
    return toks


def main():
    os.makedirs(EXT, exist_ok=True)
    music_files = [
        os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "correct-20min", "final", "vol1-inst-600s.wav"),
        os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "correct-20min", "final", "vol2-inst-600s.wav"),
        os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "correct-20min", "final", "vol1-narr-600s.wav"),
        os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "correct-20min", "final", "vol2-narr-600s.wav"),
        os.path.join(BASE, "imgjob", "output", "jiayibingding-sax.wav"),
        os.path.join(BASE, "imgjob", "output", "jiayibingding-sax-v2.wav"),
    ]
    music = []
    for i, p in enumerate(music_files):
        if not os.path.exists(p): print("MISS music", p); continue
        title = os.path.splitext(os.path.basename(p))[0]
        for j, st in enumerate((5.0, 35.0, 65.0, 95.0, 125.0, 155.0, 185.0, 215.0)):
            music.append({"id": f"mus-{i}-{j}", "modality": "music", "title": title, "source": p,
                          "segment_start_s": st, "dur_s": 8.0, "tokens": audio_tokens(p, st, 8.0),
                          "split": "train" if j < 5 else "dev"})
    json.dump({"note": "music v3: 8 segments per track (5 train/3 dev); same-track segments; not independent", "cards": music},
              open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    image = []
    sk = json.load(open(os.path.join(ROOT, "教材", "sketches", "sketches.json"), encoding="utf-8"))
    for s in sk["sketches"]:
        p = os.path.join(ROOT, "教材", "sketches", s["file"]); label = s["label"]
        for tf, split in (("orig", "train"), ("flip", "train"), ("rot90", "dev"), ("rot180", "dev")):
            image.append({"id": f"img-sk-{s['file'].split('.')[0]}-{tf}", "modality": "image", "title": label,
                          "kind": f"sketch_{tf}", "source": p, "tokens": image_tokens(p, tf), "split": split})
    cg = sorted(glob.glob(os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "cg", "*.png")))
    for i, p in enumerate(cg):
        image.append({"id": f"img-cg-{i}", "modality": "image", "title": os.path.splitext(os.path.basename(p))[0],
                      "kind": "cg", "source": p, "tokens": image_tokens(p, "orig"),
                      "split": "train" if i < max(1, len(cg) - 2) else "dev"})
    json.dump({"note": "image v3: 8 sketches x (orig/flip train, rot90/rot180 dev) + CG; dev are unseen transforms of same sketches, NOT independent images",
               "cards": image}, open(os.path.join(EXT, "image_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    vids = [
        os.path.join(BASE, "_ref", "boot-src", "assets", "videos", "1.mp4"),
        os.path.join(BASE, "_ref", "boot-src", "assets", "videos", "2.mp4"),
        os.path.join(BASE, "_ref", "boot-src", "assets", "videos", "3.mp4"),
        os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "preview", "vol1-50s-preview.mp4"),
        os.path.join(BASE, "ComfyUI", "output", "wan", "wan5b-gguf-cg01_00002_720p25.mp4"),
        os.path.join(BASE, "_ref", "DeepSeek-splash-animation-main", "assets", "default.mp4"),
        os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "full", "vol1-600s-animatic.mp4"),
        os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "full", "vol2-600s-animatic.mp4"),
    ]
    video = []
    for i, p in enumerate(vids):
        if not os.path.exists(p): print("MISS video", p); continue
        title = os.path.splitext(os.path.basename(p))[0]
        for j, (st, split) in enumerate(((0.0, "train"), (5.0, "train"), (10.0, "dev"))):
            video.append({"id": f"vid-{i}-{j}", "modality": "video", "title": title, "source": p,
                          "segment_start_s": st, "frames": 6, "tokens": video_tokens(p, 6, st), "split": split})
    json.dump({"note": "video v3: 3 time segments per video (0/5s train,10s dev); same video segments; not independent",
               "cards": video}, open(os.path.join(EXT, "video_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    text = json.load(open(os.path.join(ROOT, "教材", "扩展", "v2", "text_cards.json"), encoding="utf-8"))["cards"]
    json.dump({"note": "text v3 = v2 book_analects chunks (260/40); no Chinese novel found; not pretending", "cards": text},
              open(os.path.join(EXT, "text_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    cat = {"note": "扩展多模态教材 v3（真实素材 + 同源变换/分段；toy；不冒充独立泛化/小说/视频理解/大模型）",
           "counts": {m: len(v) for m, v in {"music": music, "image": image, "video": video, "text": text}.items()},
           "splits": {m: {"train": sum(1 for c in v if c["split"] == "train"), "dev": sum(1 for c in v if c["split"] == "dev")}
                      for m, v in {"music": music, "image": image, "video": video, "text": text}.items()},
           "dev_caveat": "music/video dev 是同曲/同视频不同时间片段；image dev 是同一线稿的 rot90/rot180 变换（CG 除外）；不是独立泛化"}
    json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(cat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
