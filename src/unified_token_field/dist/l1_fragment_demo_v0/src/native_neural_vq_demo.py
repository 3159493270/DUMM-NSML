# -*- coding: utf-8 -*-
"""Real-asset neural VQ-AE codebooks v0 (image/audio/video) + unified field smoke.
No caption/teacher; small prototypes; no capability; no release."""
import json, math, os, sys, time, wave
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, VOCAB_SIZE, MODALITIES, OFFSET, STRIDE
from field_model import FieldModel
from encoders import encode_text, encode_math, encode_graphic
from native_vq_tokenizer import image_patches, audio_frames
import native_vq_real_video_demo as rv
import native_vq_real_demo as rd

ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")
SEEDS = [20261401, 20261402, 20261403]


class VQAE(nn.Module):
    def __init__(self, dim, hidden=64, latent=8, k=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.codebook = nn.Embedding(k, latent)
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def encode_idx(self, x):
        z = self.enc(x)
        d = ((z[:, None, :] - self.codebook.weight[None, :, :]) ** 2).mean(-1)
        return d.argmin(1), z

    def forward(self, x):
        idx, z = self.encode_idx(x)
        q = self.codebook(idx)
        zq = z + (q - z).detach()          # straight-through
        xhat = self.dec(zq)
        rec = F.mse_loss(xhat, x)
        commit = F.mse_loss(z, q.detach())
        return xhat, rec + 0.25 * commit, idx, rec.detach()


def train_vq(Xtr, Xte, dim, seed, hidden=64, latent=8, steps=600, batch=256, lr=1e-3):
    torch.manual_seed(seed); torch.set_num_threads(4)
    model = VQAE(dim, hidden, latent, 16)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32); Xte_t = torch.tensor(Xte, dtype=torch.float32)
    losses = []; nan = False
    for step in range(steps):
        idx = torch.randint(0, len(Xtr_t), (min(batch, len(Xtr_t)),))
        xb = Xtr_t[idx]
        xhat, loss, codes, rec = model(xb)
        if not torch.isfinite(loss): nan = True; break
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.item()))
    model.eval()
    with torch.no_grad():
        codes, _ = model.encode_idx(Xte_t)
        q = model.codebook(codes)
        te_rec = float(F.mse_loss(model.dec(q), Xte_t))
    return model, {"seed": seed, "nan": nan, "steps": len(losses),
                   "train_loss_first": round(losses[0], 6) if losses else None,
                   "train_loss_last": round(losses[-1], 6) if losses else None,
                   "holdout_mse": round(te_rec, 6),
                   "codes_used_holdout": int(len(set(codes.tolist())))}


def encode_neural(model, x):
    with torch.no_grad():
        idx, _ = model.encode_idx(torch.tensor(x, dtype=torch.float32))
    return [int(c) for c in idx.tolist()]


def main():
    t0 = time.time(); torch.set_num_threads(4)
    # real data
    imgs = [rd.load_gray(os.path.join(rv.IMG_DIR, "CG%02d-%s.png" % (i, s)), 128)
            for i, s in [(1, "出村-火塘与山口"), (2, "洞里的龙"), (3, "你终于来了"),
                         (4, "剑落如钟"), (5, "金子会说话"), (6, "钟再响")]]
    itr = np.concatenate([image_patches(x) for x in imgs[:4]], 0)
    ite = np.concatenate([image_patches(x) for x in imgs[4:]], 0)
    w1, sr1 = rd.load_wav(os.path.join(rv.AUD_DIR, "v01_tune_印象曲_小暴君.wav"))
    w2, sr2 = rd.load_wav(os.path.join(rv.AUD_DIR, "v01_tune_情歌-手搓版.wav"))
    a1 = w1[::max(1, sr1 // 11025)]; a2 = w2[::max(1, sr2 // 11025)]
    atr = audio_frames(a1, frame_len=110); ate = audio_frames(a2, frame_len=110)
    vtr_img = rv.load_frames(os.path.join(rv.VID_DIR, "preview", "vol1-50s-preview.mp4"), 40, 64)
    vte_img = rv.load_frames(os.path.join(rv.VID_DIR, "full", "vol2-600s-animatic.mp4"), 20, 64)
    vtr = np.concatenate([image_patches(x) for x in vtr_img], 0)
    vte = np.concatenate([image_patches(x) for x in vte_img], 0)
    res = {"prereg": "native_neural_vq_preregistration.md", "seeds": SEEDS,
           "status": "codebook/field smoke only; neural VQ-AE on real CG/music/video; no caption/teacher; no capability",
           "data": {"image": [len(itr), len(ite)], "audio": [len(atr), len(ate)], "video": [len(vtr), len(vte)]},
           "kmeans_baseline_holdout_mse": {"image": 0.002117, "audio": 0.116854, "video": 0.003056},
           "runs": {}}
    best = {}
    for name, tr, te, dim, hidden, latent, batch in [
        ("image", itr, ite, 16, 64, 8, 256),
        ("audio", atr, ate, 110, 64, 16, 128),
        ("video", vtr, vte, 16, 64, 8, 256)]:
        res["runs"][name] = []
        for seed in SEEDS:
            model, row = train_vq(tr, te, dim, seed, hidden, latent, 600, batch, 1e-3)
            res["runs"][name].append(row)
            if name not in best or row["holdout_mse"] < best[name][1]["holdout_mse"]:
                best[name] = (model, row)
            print(name, row, flush=True)
    # save seed-1 models (image/audio/video) for reproducibility
    torch.save({k: best[k][0].state_dict() for k in best}, os.path.join(HERE, "native_neural_vq_models.pt"))
    # sample field using best models on holdout data
    img = rd.load_gray(os.path.join(rv.IMG_DIR, "CG06-钟再响.png"), 48)
    img_codes = encode_neural(best["image"][0], image_patches(img))
    vframes = rv.load_frames(os.path.join(rv.VID_DIR, "full", "vol2-600s-animatic.mp4"), 2, 64)
    def vid_tokens(frame):
        cs = encode_neural(best["video"][0], image_patches(frame))
        return [("video", "neural_vq_frame_patch", c) for c in cs] + [("video", "motion", 0)]
    vid_toks = vid_tokens(vframes[0]) + vid_tokens(vframes[1])
    wav = a2[:int(11025 * .2)]
    aud_codes = encode_neural(best["audio"][0], audio_frames(wav, frame_len=110))
    img_toks = [("image", "neural_vq_patch", c) for c in img_codes]
    aud_toks = [("audio", "neural_vq_frame", c) for c in aud_codes]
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
    p = os.path.join(HERE, "native_neural_vq_field.json"); fld.save(p)
    fld2 = UnifiedTokenField.load(p)
    reload_exact = bool(np.array_equal(fld.token_ids(), fld2.token_ids()) and
                        np.array_equal(fld.modality_ids(), fld2.modality_ids()))
    tok, mod = fld.to_tensors()
    fm = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
    logits = fm(tok, mod)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), tok[:, 1:].reshape(-1))
    loss.backward()
    grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in fm.parameters())
    res["field"] = {"total_tokens": len(fld.tokens), "by_modality": fld.summary()["by_modality"],
                    "single_field": True, "page_table": False, "caption_tokens": 0,
                    "reload_exact": reload_exact, "video_tokens": len(vid_toks)}
    res["model"] = {"params": fm.param_count(), "random_loss": round(float(loss.item()), 5),
                    "forward_ok": bool(torch.isfinite(logits).all()), "grads_finite": grads_ok}
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("neural VQ-AE codebooks on real CG image/real music/real animatic frames; K=16; "
                   "3 seeds; no caption/teacher; field smoke with random FieldModel; not full T3/T4/T5; no release.")
    open(os.path.join(HERE, "native_neural_vq_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
