# -*- coding: utf-8 -*-
"""Data-learned native codebooks (k-means) for raw image patches / audio frames,
then put raw image/audio/video tokens + text/math/graphic tokens + 118 atomic
相元 tokens into ONE flat unified field. Prototype/smoke only; NOT neural VQ,
NOT trained decoder, NOT capability."""
import json, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, VOCAB_SIZE, MODALITIES, OFFSET
from field_model import FieldModel
from encoders import encode_text, encode_math, encode_graphic
from native_vq_tokenizer import (KMeansCodebook, image_patches, audio_frames,
                                 encode_image, encode_audio, encode_video)

ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")


def gen_images(n=48, size=16, seed=20261223):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    X = xx / (size - 1); Y = yy / (size - 1)
    out = []
    for i in range(n):
        f = 1 + (i % 5)
        ph = rng.uniform(0, 2 * math.pi)
        if i % 4 == 0:
            a = 0.5 + 0.45 * np.sin(2 * math.pi * (f * X + ph)) * np.cos(2 * math.pi * (Y + ph))
        elif i % 4 == 1:
            a = (((np.floor(X * f) + np.floor(Y * f)) % 2) * 0.8 - 0.4)
        elif i % 4 == 2:
            a = 0.5 - np.sqrt((X - rng.uniform(.2, .8)) ** 2 + (Y - rng.uniform(.2, .8)) ** 2)
        else:
            base = rng.normal(0, 0.15, (size // 4, size // 4))
            a = np.kron(base, np.ones((4, 4))) + 0.2 * np.sin(2 * math.pi * (f * X + ph))
        out.append((a + rng.normal(0, .02, a.shape)).astype(np.float32))
    return out


def gen_waves(n=48, sr=8000, dur=0.16, seed=20261224):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    out = []
    for i in range(n):
        f = [220, 330, 440, 660, 880][i % 5]
        kind = i % 4
        if kind == 0:
            w = 0.6 * np.sin(2 * math.pi * f * t)
        elif kind == 1:
            w = 0.5 * np.sin(2 * math.pi * (f + 600 * t / dur) * t)
        elif kind == 2:
            w = 0.35 * np.sin(2 * math.pi * f * t) + 0.35 * np.sin(2 * math.pi * 2 * f * t)
        else:
            w = 0.4 * rng.normal(0, 1, len(t))
        env = np.minimum(1.0, np.arange(len(t)) / (0.01 * sr)) * np.exp(-t * 3)
        out.append((w * env).astype(np.float32))
    return out


def main():
    torch.set_num_threads(2); torch.manual_seed(0)
    imgs = gen_images(); waves = gen_waves()
    # image patches: 16 patches per 16x16 image; train 36 images, holdout 12
    tr = np.concatenate([image_patches(im) for im in imgs[:36]], 0)
    te = np.concatenate([image_patches(im) for im in imgs[36:]], 0)
    img_cb = KMeansCodebook(k=16, seed=1).fit(tr)
    # audio frames: 16 frames per 0.16s waveform; train 36, holdout 12
    atr = np.concatenate([audio_frames(w) for w in waves[:36]], 0)
    ate = np.concatenate([audio_frames(w) for w in waves[36:]], 0)
    aud_cb = KMeansCodebook(k=16, seed=2).fit(atr)
    # save codebooks
    np.savez_compressed(os.path.join(HERE, "native_vq_codebooks.npz"),
                        image_codebook=img_cb.codebook, audio_codebook=aud_cb.codebook)
    # raw demo inputs
    yy, xx = np.mgrid[0:12, 0:12].astype(np.float32)
    img = (0.5 + 0.4 * np.sin(0.7 * xx + 0.5 * yy)).astype(np.float32)
    sr = 8000; t = np.arange(int(sr * .12)) / sr
    wave = (0.6 * np.sin(2 * math.pi * 220 * t) * (1 - 0.5 * t / t[-1])).astype(np.float32)
    v0 = img; v1 = np.roll(img, 4, axis=1)
    graphic = [("M", 2, 2), ("L", 10, 2), ("L", 10, 10), ("L", 2, 10), ("Z",),
               ("FILL", 8, 3, 1)]
    raw = {
        "text": encode_text("你好，小家伙。"),
        "math": encode_math("1+1=2"),
        "image": encode_image(img, img_cb),
        "graphic": encode_graphic(graphic),
        "audio": encode_audio(wave, aud_cb),
        "video": encode_video([v0, v1], img_cb),
    }
    atoms = []
    for fn in ("math_atoms.jsonl", "language_atoms.jsonl", "multimodal_atoms.jsonl"):
        for line in open(os.path.join(ATOM_DIR, fn), encoding="utf-8"):
            if line.strip(): atoms.append(json.loads(line))
    fld = UnifiedTokenField()
    for m in raw:
        fld.append_many(raw[m])
    for i, a in enumerate(atoms):
        fld.append("xiangyuan", f"{a['domain']}:{a['kind']}", i)
    fld.assert_unified()
    out_path = os.path.join(HERE, "native_vq_field.json")
    fld.save(out_path)
    fld2 = UnifiedTokenField.load(out_path)
    reload_exact = bool(np.array_equal(fld.token_ids(), fld2.token_ids()) and
                        np.array_equal(fld.modality_ids(), fld2.modality_ids()))
    tok, mod = fld.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
    logits = model(tok, mod)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), tok[:, 1:].reshape(-1))
    loss.backward()
    grads_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    res = {
        "prototype": "unified_token_field_v0 + native_vq_tokenizer (k-means codebooks)",
        "status": "protocol/smoke only; NOT neural VQ; NOT trained decoder; NOT capability",
        "codebook": {
            "image_k": img_cb.k, "audio_k": aud_cb.k,
            "image_train_patches": int(len(tr)), "image_holdout_patches": int(len(te)),
            "audio_train_frames": int(len(atr)), "audio_holdout_frames": int(len(ate)),
            "image_train_mse": round(img_cb.mse(tr), 6), "image_holdout_mse": round(img_cb.mse(te), 6),
            "audio_train_mse": round(aud_cb.mse(atr), 6), "audio_holdout_mse": round(aud_cb.mse(ate), 6),
            "learned_from": "raw synthetic image patches / raw synthetic audio frames; k-means only; no text captions"
        },
        "token_counts": {m: len(raw[m]) for m in raw},
        "atom_tokens": len(atoms),
        "total_tokens": len(fld.tokens),
        "single_field": True, "page_table": False, "nsml_pages": False,
        "caption_tokens": 0, "reload_exact": reload_exact,
        "model": {"name": "FieldModel(1-layer GRU, shared token embedding + modality embedding)",
                  "params": model.param_count(), "d": 48,
                  "forward_ok": bool(torch.isfinite(logits).all()),
                  "random_loss": float(loss.item()), "backward_grads_finite": grads_ok},
        "note": "Data-learned k-means codebooks replace hand quantizers for image/audio; all tokens still in one flat field; no training, no capability, no release."
    }
    open(os.path.join(HERE, "native_vq_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))
    if not (reload_exact and grads_ok and res["model"]["forward_ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
