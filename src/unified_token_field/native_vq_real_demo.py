# -*- coding: utf-8 -*-
"""Real-asset native codebook v0: k-means on REAL CG image patches + REAL music
wav frames; put their tokens into ONE flat field with text/math/graphic + atoms.
No captions; no image/audio model training; codebook-only prototype; no release."""
import json, os, sys, time, wave
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import (UnifiedTokenField, VOCAB_SIZE, MODALITIES, MODALITY_IDS, OFFSET, STRIDE, FieldToken)
from field_model import FieldModel
from encoders import encode_text, encode_math, encode_graphic
from native_vq_tokenizer import KMeansCodebook, image_patches, audio_frames

IMG_DIR = r"G:\DSH RUN\ace-step\out\v15-two-volumes\cg"
AUD_DIR = r"G:\DSH RUN\v41_nsml_min\_preview\out"
ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")


def load_gray(path, size):
    im = Image.open(path).convert("L").resize((size, size))
    return np.asarray(im, dtype=np.float32) / 255.0


def load_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate(); n = w.getnframes(); ch = w.getnchannels()
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1: a = a.reshape(-1, ch).mean(1)
    return a, sr


def main():
    torch.set_num_threads(2); torch.manual_seed(0); t0 = time.time()
    imgs = [load_gray(os.path.join(IMG_DIR, "CG%02d-%s.png" % (i, s)), 128)
            for i, s in [(1, "出村-火塘与山口"), (2, "洞里的龙"), (3, "你终于来了"),
                         (4, "剑落如钟"), (5, "金子会说话"), (6, "钟再响")]]
    tr_img = np.concatenate([image_patches(x) for x in imgs[:4]], 0)
    te_img = np.concatenate([image_patches(x) for x in imgs[4:]], 0)
    img_cb = KMeansCodebook(k=16, seed=1).fit(tr_img)
    # real audio: 2 music tracks; decimate 44.1k -> ~11k; 10 ms frames ~110 samples
    w1, sr1 = load_wav(os.path.join(AUD_DIR, "v01_tune_印象曲_小暴君.wav"))
    w2, sr2 = load_wav(os.path.join(AUD_DIR, "v01_tune_情歌-手搓版.wav"))
    a1 = w1[::max(1, sr1 // 11025)]; a2 = w2[::max(1, sr2 // 11025)]
    tr_aud = audio_frames(a1, frame_len=110)
    te_aud = audio_frames(a2, frame_len=110)
    aud_cb = KMeansCodebook(k=16, seed=2).fit(tr_aud)
    np.savez_compressed(os.path.join(HERE, "native_vq_real_codebooks.npz"),
                        image_codebook=img_cb.codebook, audio_codebook=aud_cb.codebook)
    # sample field: holdout CG06 (48x48) image patches + holdout track2 20 frames + text/math/graphic + atoms
    img = load_gray(os.path.join(IMG_DIR, "CG06-钟再响.png"), 48)
    img_toks = [("image", "vq_patch", int(c)) for c in img_cb.encode(image_patches(img))]
    wav = a2[:int(11025 * .2)]
    aud_toks = [("audio", "vq_frame", int(c)) for c in aud_cb.encode(audio_frames(wav, frame_len=110))]
    text_toks = encode_text("你好，小家伙。")
    math_toks = encode_math("1+1=2")
    graphic_toks = encode_graphic([("M", 2, 2), ("L", 10, 2), ("L", 10, 10), ("Z",)])
    atoms = []
    for fn in ("math_atoms.jsonl", "language_atoms.jsonl", "multimodal_atoms.jsonl"):
        for line in open(os.path.join(ATOM_DIR, fn), encoding="utf-8"):
            if line.strip(): atoms.append(json.loads(line))
    fld = UnifiedTokenField()
    for toks in (text_toks, math_toks, img_toks, graphic_toks, aud_toks):
        fld.append_many(toks)
    for i, a in enumerate(atoms):
        fld.append("xiangyuan", f"{a['domain']}:{a['kind']}", i)
    fld.assert_unified()
    out_path = os.path.join(HERE, "native_vq_real_field.json"); fld.save(out_path)
    fld2 = UnifiedTokenField.load(out_path)
    reload_exact = bool(np.array_equal(fld.token_ids(), fld2.token_ids()) and
                        np.array_equal(fld.modality_ids(), fld2.modality_ids()))
    tok, mod = fld.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
    logits = model(tok, mod)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), tok[:, 1:].reshape(-1))
    loss.backward()
    grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    res = {"prototype": "unified_token_field_v0 + real-asset native k-means codebooks",
           "status": "codebook/field smoke only; codebook source is REAL project CG/music; no caption; no training of encoder/decoder; no capability",
           "image": {"source": "6 CG images (G:/DSH RUN/ace-step/out/v15-two-volumes/cg); 4 train / 2 holdout; 128x128 grayscale; 4x4 patches",
                     "train_patches": int(len(tr_img)), "holdout_patches": int(len(te_img)),
                     "train_mse": round(img_cb.mse(tr_img), 6), "holdout_mse": round(img_cb.mse(te_img), 6)},
           "audio": {"source": "2 real music wavs (_preview/out); track1 train / track2 holdout; ~11k mono; 10ms frames",
                     "train_frames": int(len(tr_aud)), "holdout_frames": int(len(te_aud)),
                     "train_mse": round(aud_cb.mse(tr_aud), 6), "holdout_mse": round(aud_cb.mse(te_aud), 6)},
           "field": {"total_tokens": len(fld.tokens), "by_modality": fld.summary()["by_modality"],
                     "single_field": True, "page_table": False, "caption_tokens": 0, "reload_exact": reload_exact,
                     "video_tokens": 0, "note": "real image/audio codebook tokens + atoms + text/math/graphic; video not in this sample"},
           "model": {"params": model.param_count(), "d": 48, "random_loss": round(float(loss.item()), 5),
                     "forward_ok": bool(torch.isfinite(logits).all()), "grads_finite": grads_ok},
           "elapsed_s": round(time.time() - t0, 1),
           "note": "k-means codebooks on real CG patch/real music frame; no neural VQ/decoder; sample field only; not full T3/T4/T5; no release."}
    open(os.path.join(HERE, "native_vq_real_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
