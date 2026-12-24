# -*- coding: utf-8 -*-
"""扩展多模态教材 v2：更多音乐片段 / 更多视频 / 更多长文本 chunk；不改冻结题集与留出。"""
import glob, json, os, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BASE = os.path.dirname(ROOT); EXT = os.path.join(ROOT, "教材", "扩展", "v2")
FFMPEG = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"


def audio_tokens(path, start=5.0, dur=8.0):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                                   "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=60)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < 256: x = np.pad(x, (0, 256 - len(x)))
    spec = np.abs(np.fft.rfft(x)); edges = np.linspace(0, len(spec), 25).astype(int)
    v = np.array([np.max(spec[a:max(a + 1, b)]) for a, b in zip(edges[:-1], edges[1:])], dtype=np.float32)
    v = np.log1p(v * 50.0); v = v / max(1e-8, float(v.max()))
    return [min(3, int(float(x) * 4.0)) for x in v]


def image_tokens(path):
    im = Image.open(path).convert("L").resize((8, 8))
    return [min(3, int(float(x) * 4.0)) for x in np.asarray(im, dtype=np.float32).reshape(-1) / 255.0]


def video_tokens(path, frames=6):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-vf", "fps=1,scale=8:8", "-frames:v", str(frames),
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=60)
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32); fsz = 8 * 8 * 3
    a = a[:fsz * frames].reshape(-1, 8, 8, 3) if len(a) >= fsz else np.zeros((1, 8, 8, 3))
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
        for j, st in enumerate((5.0, 35.0, 65.0, 95.0, 125.0, 155.0)):
            music.append({"id": f"mus-{i}-{j}", "modality": "music", "title": title, "source": p,
                          "segment_start_s": st, "dur_s": 8.0, "tokens": audio_tokens(p, st, 8.0),
                          "split": "train" if j < 4 else "dev"})
    json.dump({"note": "music v2: 6 tracks x 6 segments, 24-band quantized tokens; train j0-3/dev j4-5 (same track segments; not independent generalization)",
               "cards": music}, open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    image = []
    sk = json.load(open(os.path.join(ROOT, "教材", "sketches", "sketches.json"), encoding="utf-8"))
    for s in sk["sketches"]:
        p = os.path.join(ROOT, "教材", "sketches", s["file"])
        image.append({"id": "img-sk-" + s["file"].split(".")[0], "modality": "image", "title": s["label"],
                      "kind": "sketch", "source": p, "tokens": image_tokens(p), "split": "train"})
    cg = sorted(glob.glob(os.path.join(BASE, "ace-step", "out", "v15-two-volumes", "cg", "*.png")))
    for i, p in enumerate(cg):
        image.append({"id": f"img-cg-{i}", "modality": "image", "title": os.path.splitext(os.path.basename(p))[0],
                      "kind": "cg", "source": p, "tokens": image_tokens(p), "split": "train" if i < max(1, len(cg) - 2) else "dev"})
    # 加 contact sheet 做一张新图（不冒充独立类）
    cs = os.path.join(ROOT, "教材", "sketches", "contact_sheet.png")
    if os.path.exists(cs):
        image.append({"id": "img-contact", "modality": "image", "title": "contact_sheet", "kind": "contact",
                      "source": cs, "tokens": image_tokens(cs), "split": "train"})
    json.dump({"note": "image v2: 8 sketches + CG + contact sheet; 8x8 grayscale quantized tokens (0..3)",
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
        video.append({"id": f"vid-{i}", "modality": "video", "title": os.path.splitext(os.path.basename(p))[0],
                      "source": p, "frames": 6, "tokens": video_tokens(p, 6), "split": "train" if i < 5 else "dev"})
    json.dump({"note": "video v2: 6 frames x RGB 8x8 mean 4-level = 18 tokens; local mp4s",
               "cards": video}, open(os.path.join(EXT, "video_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))].replace("\r\n", "\n")
    chunks = [body[i:i + 128] for i in range(0, max(0, len(body) - 128), 80)]
    text = [{"id": f"txt-{i:04d}", "modality": "text", "title": "book_analects", "source": "book_analects.txt",
             "text": c, "split": "train" if i < 260 else "dev"} for i, c in enumerate(chunks[:300])]
    json.dump({"note": "long text v2: book_analects 300 chunks (128 chars; 260 train/40 dev); no Chinese novel found locally; not pretending",
               "cards": text}, open(os.path.join(EXT, "text_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    l0 = json.load(open(os.path.join(HERE, "asst_school_L0_all_vocab.json"), encoding="utf-8"))["vocab"]
    cat = {"note": "扩展多模态教材 v2；toy；不冒充小说/视频理解/大模型",
           "counts": {"music": len(music), "image": len(image), "video": len(video), "text": len(text)},
           "splits": {m: {"train": sum(1 for c in v if c.get("split", "train") == "train"), "dev": sum(1 for c in v if c.get("split") == "dev")}
                      for m, v in {"music": music, "image": image, "video": video, "text": text}.items()},
           "mm_vocab_note": "同 v1：V=512，text 0..325，特殊 384..389，value 400..403"}
    json.dump(cat, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(cat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
