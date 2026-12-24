# -*- coding: utf-8 -*-
"""Add REAL video frames to the unified field: train a k-means video codebook on
real animatic frames (vol1 preview train / vol2 holdout), encode patch + motion
tokens, and put them in one flat field with real CG image/audio codebook tokens,
text/math/graphic and atoms. No captions; codebook/field smoke only; no release."""
import json, os, sys, time, wave
import numpy as np
import torch
import torch.nn.functional as F
import av
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, VOCAB_SIZE, MODALITIES
from field_model import FieldModel
from encoders import encode_text, encode_math, encode_graphic
from native_vq_tokenizer import KMeansCodebook, image_patches, audio_frames, encode_image, encode_audio, encode_video

VID_DIR = r"G:\DSH RUN\ace-step\out\v15-two-volumes"
IMG_DIR = os.path.join(VID_DIR, "cg")
AUD_DIR = r"G:\DSH RUN\v41_nsml_min\_preview\out"
ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")


def load_frames(path, n, size=64):
    c = av.open(path); vs = c.streams.video[0]; out = []
    for i, fr in enumerate(c.decode(vs)):
        if i >= n: break
        im = fr.to_image().convert("L").resize((size, size))
        out.append(np.asarray(im, dtype=np.float32) / 255.0)
    c.close(); return out


def load_gray(path, size):
    return np.asarray(Image.open(path).convert("L").resize((size, size)), dtype=np.float32) / 255.0


def load_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate(); n = w.getnframes(); ch = w.getnchannels(); raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1: a = a.reshape(-1, ch).mean(1)
    return a, sr


def main():
    torch.set_num_threads(2); torch.manual_seed(0); t0 = time.time()
    # real video frames: vol1 preview train, vol2 animatic holdout
    vtr_img = load_frames(os.path.join(VID_DIR, "preview", "vol1-50s-preview.mp4"), 40, 64)
    vte_img = load_frames(os.path.join(VID_DIR, "full", "vol2-600s-animatic.mp4"), 20, 64)
    vtr = np.concatenate([image_patches(x) for x in vtr_img], 0)
    vte = np.concatenate([image_patches(x) for x in vte_img], 0)
    vcb = KMeansCodebook(k=16, seed=3).fit(vtr)
    np.savez_compressed(os.path.join(HERE, "native_vq_real_video_codebook.npz"),
                        video_codebook=vcb.codebook)
    # reuse real CG image/audio codebooks
    z = np.load(os.path.join(HERE, "native_vq_real_codebooks.npz"))
    img_cb = KMeansCodebook(k=16); img_cb.codebook = z["image_codebook"]
    aud_cb = KMeansCodebook(k=16); aud_cb.codebook = z["audio_codebook"]
    # sample field: real holdout image 48x48, real holdout video 2 frames 64x64,
    # real holdout audio 0.2s, text/math/graphic, + 118 atoms
    img = load_gray(os.path.join(IMG_DIR, "CG06-钟再响.png"), 48)
    img_toks = encode_image(img, img_cb)
    vframes = load_frames(os.path.join(VID_DIR, "full", "vol2-600s-animatic.mp4"), 2, 64)
    vid_toks = encode_video(vframes, vcb)
    wav, sr = load_wav(os.path.join(AUD_DIR, "v01_tune_情歌-手搓版.wav"))
    wav = wav[::max(1, sr // 11025)][:int(11025 * .2)]
    aud_toks = encode_audio(wav, aud_cb, frame_len=110)
    text_toks = encode_text("你好，小家伙。")
    math_toks = encode_math("1+1=2")
    graphic_toks = encode_graphic([("M", 2, 2), ("L", 10, 2), ("L", 10, 10), ("Z",)])
    atoms = []
    for fn in ("math_atoms.jsonl", "language_atoms.jsonl", "multimodal_atoms.jsonl"):
        for line in open(os.path.join(ATOM_DIR, fn), encoding="utf-8"):
            if line.strip(): atoms.append(json.loads(line))
    fld = UnifiedTokenField()
    for toks in (text_toks, math_toks, img_toks, graphic_toks, aud_toks, vid_toks):
        fld.append_many(toks)
    for i, a in enumerate(atoms):
        fld.append("xiangyuan", f"{a['domain']}:{a['kind']}", i)
    fld.assert_unified()
    p = os.path.join(HERE, "native_vq_real_video_field.json"); fld.save(p)
    fld2 = UnifiedTokenField.load(p)
    reload_exact = bool(np.array_equal(fld.token_ids(), fld2.token_ids()) and
                        np.array_equal(fld.modality_ids(), fld2.modality_ids()))
    tok, mod = fld.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
    logits = model(tok, mod)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), tok[:, 1:].reshape(-1))
    loss.backward()
    grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    res = {
        "prototype": "unified_token_field_v0 + real video codebook + real CG image/audio codebooks",
        "status": "codebook/field smoke only; REAL project video/CG/music codebook source; no caption; no encoder/decoder training; no capability",
        "video": {"train_source": "vol1-50s-preview.mp4 (40 frames)", "holdout_source": "vol2-600s-animatic.mp4 (20 frames)",
                  "size": 64, "patch": "4x4", "train_patches": int(len(vtr)), "holdout_patches": int(len(vte)),
                  "train_mse": round(vcb.mse(vtr), 6), "holdout_mse": round(vcb.mse(vte), 6)},
        "field": {"total_tokens": len(fld.tokens), "by_modality": fld.summary()["by_modality"],
                  "single_field": True, "page_table": False, "caption_tokens": 0, "reload_exact": reload_exact,
                  "video_tokens": len(vid_toks), "note": "real image/audio/video codebook tokens + atoms + text/math/graphic; video 2 frames + motion"},
        "model": {"params": model.param_count(), "d": 48, "random_loss": round(float(loss.item()), 5),
                  "forward_ok": bool(torch.isfinite(logits).all()), "grads_finite": grads_ok},
        "elapsed_s": round(time.time() - t0, 1),
        "note": "real project video/CG/music k-means codebooks; no neural VQ/decoder; field smoke only; not full T3/T4/T5; no release."
    }
    open(os.path.join(HERE, "native_vq_real_video_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
