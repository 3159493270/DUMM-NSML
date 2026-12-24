# -*- coding: utf-8 -*-
"""构建扩展多模态教材包 v1：音乐 / 图片 / 视频 / 长文本(小说位)。
只读取本机素材；写入 教材/扩展/；不改冻结教材 55 条/留出 18 条。"""
import glob, json, os, subprocess, sys, wave
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
EXT = os.path.join(ROOT, "教材", "扩展")
FFMPEG = r"G:\Station\tools\ffmpeg\bin\ffmpeg.exe"
L0V = os.path.join(HERE, "asst_school_L0_all_vocab.json")


def audio_tokens(path, start=5.0, dur=8.0):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                                   "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=60)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < 256: x = np.pad(x, (0, 256 - len(x)))
    spec = np.abs(np.fft.rfft(x)); edges = np.linspace(0, len(spec), 25).astype(int)
    v = np.array([np.max(spec[a:max(a + 1, b)]) for a, b in zip(edges[:-1], edges[1:])], dtype=np.float32)
    v = np.log1p(v * 50.0); v = v / max(1e-8, float(v.max()))
    toks = [min(3, int(float(x) * 4.0)) for x in v]
    return toks, [round(float(x), 3) for x in v]


def image_tokens(path):
    im = Image.open(path).convert("L").resize((8, 8))
    a = np.asarray(im, dtype=np.float32) / 255.0
    return [min(3, int(float(x) * 4.0)) for x in a.reshape(-1)]


def video_tokens(path, frames=4):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", path, "-vf", "fps=1,scale=8:8", "-frames:v", str(frames),
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=60)
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
    fsz = 8 * 8 * 3; a = a[:fsz * frames]
    a = a.reshape(-1, 8, 8, 3) if len(a) == fsz * frames else a[:fsz].reshape(1, 8, 8, 3)
    toks = []
    for j in range(frames):
        fr = a[j] if j < len(a) else np.zeros((8, 8, 3), dtype=np.float32)
        for c in range(3):
            toks.append(min(3, int(float(fr[..., c].mean()) / 255.0 * 4.0)))
    return toks


def main():
    os.makedirs(EXT, exist_ok=True)
    # 1) music: 6 tracks × 2 segments = 12 cards
    base = os.path.dirname(ROOT); music_files = [
        os.path.join(base, "ace-step", "out", "v15-two-volumes", "correct-20min", "final", "vol1-inst-600s.wav"),
        os.path.join(base, "ace-step", "out", "v15-two-volumes", "correct-20min", "final", "vol2-inst-600s.wav"),
        os.path.join(base, "ace-step", "out", "v15-two-volumes", "correct-20min", "final", "vol1-narr-600s.wav"),
        os.path.join(base, "ace-step", "out", "v15-two-volumes", "correct-20min", "final", "vol2-narr-600s.wav"),
        os.path.join(base, "imgjob", "output", "jiayibingding-sax.wav"),
        os.path.join(base, "imgjob", "output", "jiayibingding-sax-v2.wav"),
    ]
    music_cards = []
    for i, p in enumerate(music_files):
        if not os.path.exists(p):
            print("MISS music", p, flush=True); continue
        title = os.path.splitext(os.path.basename(p))[0]
        for j, start in enumerate((5.0, 65.0)):
            toks, feats = audio_tokens(p, start=start, dur=8.0)
            music_cards.append({"id": f"mus-{i}-{j}", "modality": "music", "title": title,
                                "segment_start_s": start, "dur_s": 8.0, "source": p,
                                "tokens": toks, "features": feats, "split": "train" if j == 0 else "dev"})
    json.dump({"note": "music cards: 24-band quantized tokens (0..3), 8s snippets; real local WAVs; not production audio understanding",
               "cards": music_cards}, open(os.path.join(EXT, "music_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 2) images: 8 sketches + CG images
    image_cards = []
    sk = json.load(open(os.path.join(ROOT, "教材", "sketches", "sketches.json"), encoding="utf-8"))
    for s in sk["sketches"]:
        p = os.path.join(ROOT, "教材", "sketches", s["file"])
        image_cards.append({"id": "img-sk-" + s["file"].split(".")[0], "modality": "image", "title": s["label"],
                            "kind": "sketch", "source": p, "tokens": image_tokens(p), "split": "train"})
    cg_dir = os.path.join(base, "ace-step", "out", "v15-two-volumes", "cg")
    for i, p in enumerate(sorted(glob.glob(os.path.join(cg_dir, "*.png")))[:6]):
        image_cards.append({"id": f"img-cg-{i}", "modality": "image", "title": os.path.splitext(os.path.basename(p))[0],
                            "kind": "cg", "source": p, "tokens": image_tokens(p), "split": "train" if i < 4 else "dev"})
    json.dump({"note": "image cards: 8x8 grayscale quantized tokens (0..3); sketches + 5-6 local CG pngs; not vision model claim",
               "cards": image_cards}, open(os.path.join(EXT, "image_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 3) videos: 4-6 local mp4s
    vid_candidates = [
        os.path.join(base, "_ref", "boot-src", "assets", "videos", "1.mp4"),
        os.path.join(base, "_ref", "boot-src", "assets", "videos", "2.mp4"),
        os.path.join(base, "_ref", "boot-src", "assets", "videos", "3.mp4"),
        os.path.join(base, "ace-step", "out", "v15-two-volumes", "preview", "vol1-50s-preview.mp4"),
        os.path.join(base, "ComfyUI", "output", "wan", "wan5b-gguf-cg01_00002_720p25.mp4"),
        os.path.join(base, "_ref", "DeepSeek-splash-animation-main", "assets", "default.mp4"),
    ]
    video_cards = []
    for i, p in enumerate(vid_candidates):
        if not os.path.exists(p): print("MISS video", p, flush=True); continue
        video_cards.append({"id": f"vid-{i}", "modality": "video", "title": os.path.splitext(os.path.basename(p))[0],
                            "source": p, "frames": 4, "tokens": video_tokens(p, frames=4),
                            "split": "train" if i % 2 == 0 else "dev"})
    json.dump({"note": "video cards: 4 frames x RGB(8x8 mean) 4-level tokens = 12 tokens; real local mp4s; not video understanding claim",
               "cards": video_cards}, open(os.path.join(EXT, "video_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 4) long text/novel slot: public-domain book chunks + dialogue sample
    book = open(os.path.join(ROOT, "book_analects.txt"), encoding="utf-8").read()
    a = book.find("*** START OF"); b = book.find("*** END OF")
    body = book[(a if a >= 0 else 0):(b if b > a else len(book))].replace("\r\n", "\n")
    chunks = []; stride = 96; size = 128
    for i in range(0, max(0, len(body) - size), stride):
        chunks.append(body[i:i + size])
    # 150 train / 30 dev deterministic
    text_cards = []
    for i, c in enumerate(chunks[:180]):
        text_cards.append({"id": f"txt-{i:04d}", "modality": "text", "title": "book_analects", "source": "book_analects.txt",
                           "text": c, "split": "train" if i < 150 else "dev"})
    json.dump({"note": "长文本/小说位：本机未找到中文小说原文，先用公版书 book_analects 英译长文 180 段（128 字符；150 train/30 dev）；不冒充小说",
               "cards": text_cards}, open(os.path.join(EXT, "text_cards.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 5) unified token vocabulary for L1MM (V=512)
    l0 = json.load(open(L0V, encoding="utf-8"))["vocab"]
    special = {"<TXT>": 384, "<IMG>": 385, "<MUS>": 386, "<VID>": 387, "<ASK>": 388, "<ANS>": 389,
               "<VAL0>": 400, "<VAL1>": 401, "<VAL2>": 402, "<VAL3>": 403}
    catalog = {
        "note": "扩展多模态教材 v1（本机真实素材；toy；不冒充小说/视频理解/大模型）",
        "created": "2026-12-21 03:20",
        "paths": {"music": "music_cards.json", "image": "image_cards.json", "video": "video_cards.json", "text": "text_cards.json"},
        "counts": {"music_cards": len(music_cards), "image_cards": len(image_cards), "video_cards": len(video_cards), "text_chunks": len(text_cards)},
        "splits": {"music_train": sum(1 for c in music_cards if c["split"] == "train"), "music_dev": sum(1 for c in music_cards if c["split"] == "dev"),
                   "image_train": sum(1 for c in image_cards if c["split"] == "train"), "image_dev": sum(1 for c in image_cards if c["split"] == "dev"),
                   "video_train": sum(1 for c in video_cards if c["split"] == "train"), "video_dev": sum(1 for c in video_cards if c["split"] == "dev"),
                   "text_train": sum(1 for c in text_cards if c["split"] == "train"), "text_dev": sum(1 for c in text_cards if c["split"] == "dev")},
        "mm_vocab": {"V": 512, "text_vocab_size": len(l0), "specials": special,
                     "value_tokens": [400, 401, 402, 403],
                     "note": "text chars 0..325; specials 384..389; quantized value tokens 400..403; V=512"},
        "source_notes": {"novel": "本机未找到中文小说原文；text_cards 用公版书英文长文代替，明确标注，不冒充小说",
                         "music": "ACE-Step 两卷生成的 4 条 600s WAV + 2 条萨克斯 WAV 的 8s 片段",
                         "image": "教材 8 张线稿 + ACE-Step 5–6 张 CG",
                         "video": "本机 6 个 mp4（boot 动画/预览/wan/default）"},
    }
    json.dump(catalog, open(os.path.join(EXT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"counts": catalog["counts"], "splits": catalog["splits"], "music_sample": music_cards[0]["tokens"][:8],
                      "image_sample": image_cards[0]["tokens"][:8], "video_sample": video_cards[0]["tokens"][:8],
                      "text_sample": text_cards[0]["text"][:60]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
