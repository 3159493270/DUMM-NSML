# -*- coding: utf-8 -*-
"""DLMPA-R7: 6-class few-shot classification on raw local assets (24x24 PNG, 8kHz WAV).
Raw pixels/waveform -> deterministic tokens; stage1 6 labeled examples; stage2 unseen test query.
Pre-registered: DLMPA-R7-预注册-20261221.md. Toy-scale real assets; not full architecture proof."""
import json, os, sys, time, wave
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import dlmpa_min as DM

OUT = os.path.join(HERE, "dlmpa_r7b_results.json")
DATA = os.path.join(ROOT, "materials_v12")
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["full", "no_delta", "no_mem"]
STEPS, BATCH, LR = 600, 16, 1e-3
WRITE, QUERY, PAD = DM.WRITE, DM.QUERY, DM.PAD
LB, MOD_IMG, MOD_AUD = DM.LB, 300, 301
CLASSES = [("image", "checker", 300), ("image", "horizontal", 300), ("image", "vertical", 300),
           ("audio", "high", 301), ("audio", "middle", 301), ("audio", "low", 301)]
# fixed tokenization: image 4x4 patches mean intensity -> 0..15; audio 16 frames peak of 8 FFT bands -> 64..71
V = 512
assert DM.PAD < V and MOD_IMG < V and MOD_AUD < V


def tok_image(path):
    im = Image.open(path).convert("L"); a = np.asarray(im, dtype=np.float32) / 255.0
    # 24x24 -> 4x4 patches of 6x6; token = mean intensity quantized to 16 bins
    patches = a.reshape(4, 6, 4, 6).mean(axis=(1, 3))
    q = np.clip((patches.reshape(-1) * 15).round(), 0, 15).astype(int)
    return q.tolist()


def tok_audio(path):
    w = wave.open(path, "rb"); n = w.getnframes(); sr = w.getframerate(); raw = w.readframes(n); w.close()
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    x = x.reshape(-1, 125)  # 2000 -> 16 frames of 125 samples
    out = []
    for fr in x:
        spec = np.abs(np.fft.rfft(fr))
        # 8 coarse bands over non-DC bins; pick peak band
        bands = np.array_split(spec[1:], 8)
        out.append(64 + int(np.argmax([b.mean() for b in bands])))
    return out


def build_data():
    train = {i: [] for i in range(6)}; test = {i: [] for i in range(6)}
    for cls, (kind, name, mod) in enumerate(CLASSES):
        for idx in range(25):
            if kind == "image":
                toks = tok_image(os.path.join(DATA, "images", f"{name}_{idx}.png"))
            else:
                toks = tok_audio(os.path.join(DATA, "audio", f"{name}_{idx}.wav"))
            item = (mod, toks)
            (train if idx < 20 else test)[cls].append(item)
    return train, test


TRAIN, TEST = build_data()


def make_batch(n, gen):
    x1s, x2s, ys = [], [], []
    for _ in range(n):
        # 每 episode 随机置换类别→标签；查询必须用 stage1 的示例记忆来映射
        perm = torch.randperm(6, generator=gen).tolist()
        s1 = [WRITE]
        for cls in range(6):
            mod, toks = TRAIN[cls][int(torch.randint(0, len(TRAIN[cls]), (1,), generator=gen))]
            s1 += [mod] + toks + [LB + perm[cls]]
        qcls = int(torch.randint(0, 6, (1,), generator=gen))
        mod, toks = TEST[qcls][int(torch.randint(0, len(TEST[qcls]), (1,), generator=gen))]
        s2 = [QUERY, mod] + toks
        x1s.append(s1); x2s.append(s2); ys.append(LB + perm[qcls])
    L1 = max(len(a) for a in x1s); L2 = max(len(a) for a in x2s)
    X1 = torch.full((n, L1), PAD, dtype=torch.long); X2 = torch.full((n, L2), PAD, dtype=torch.long)
    for i, (a, b) in enumerate(zip(x1s, x2s)):
        X1[i, :len(a)] = torch.tensor(a); X2[i, :len(b)] = torch.tensor(b)
    return X1, X2, torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        _, mems = m.encode(X1)
        pred = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train_one(variant, seed, device):
    torch.manual_seed(seed)
    m = DM.DLMPAModel().to(device)
    m.use_mem = variant != "no_mem"; m.use_delta = variant == "full"
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = make_batch(BATCH, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        _, mems = m.encode(X1)
        logits = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 300 == 0: print(variant, seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": variant, "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R7b raw-asset 6-class few-shot classification with per-episode randomized label permutation; fast path; toy-scale, not full architecture proof",
           "pre_registration": "DLMPA-R7b-预注册-20261221.md", "device": str(device),
           "params": sum(p.numel() for p in DM.DLMPAModel().parameters()), "steps": STEPS, "batch": BATCH,
           "seeds": SEEDS, "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        for s in SEEDS:
            r = train_one(v, s, device); res["runs"][v].append(r)
            print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        full = res["runs"]["full"][i]["acc"]; nd = res["runs"]["no_delta"][i]["acc"]; nm = res["runs"]["no_mem"][i]["acc"]
        rows.append({"seed": s, "full": full, "no_delta": nd, "no_mem": nm,
                     "full_minus_no_delta": round(full - nd, 4),
                     "passed_seed": bool(full >= .80 and nm <= .35 and full - nd >= .10)})
    res["gate_rows"] = rows; res["passed_prereg"] = bool(all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
