# -*- coding: utf-8 -*-
"""DLMPA-R10: fixed raw tokenization (orientation + fine frequency) + context baseline.
Pre-registered: DLMPA-R10-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time, wave
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import dlmpa_min as DM

OUT = os.path.join(HERE, "dlmpa_r10_results.json")
DATA = os.path.join(ROOT, "materials_v12")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 2000, 16, 1e-3
WRITE, QUERY, PAD = DM.WRITE, DM.QUERY, DM.PAD
LB, MOD_IMG, MOD_AUD = DM.LB, 300, 301
CLASSES = [("image", "checker", 300), ("image", "horizontal", 300), ("image", "vertical", 300),
           ("audio", "high", 301), ("audio", "middle", 301), ("audio", "low", 301)]
V = 512


def tok_image(path):
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    patches = a.reshape(4, 6, 4, 6)  # rows, patch-row, cols, patch-col
    out = []
    for r in range(4):
        for c in range(4):
            p = patches[r, :, c, :]
            row_means = p.mean(axis=1); col_means = p.mean(axis=0)
            rs = float(np.std(row_means)); cs = float(np.std(col_means))
            if rs > .05 and cs > .05: orient = 3
            elif rs > cs and rs > .05: orient = 1
            elif cs > rs and cs > .05: orient = 2
            else: orient = 0
            mean_bin = int(np.clip(round(float(p.mean()) * 15), 0, 15))
            out.append(mean_bin * 4 + orient)
    return out


def tok_audio(path):
    w = wave.open(path, "rb"); n = w.getnframes(); raw = w.readframes(n); w.close()
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 125)
    out = []
    for fr in x:
        spec = np.abs(np.fft.rfft(fr))
        b = int(np.argmax(spec[1:])) if len(spec) > 1 else 0
        out.append(64 + min(b, 61))
    return out


def build_data():
    train = {i: [] for i in range(6)}; test = {i: [] for i in range(6)}
    for cls, (kind, name, mod) in enumerate(CLASSES):
        for idx in range(25):
            toks = tok_image(os.path.join(DATA, "images", f"{name}_{idx}.png")) if kind == "image" \
                else tok_audio(os.path.join(DATA, "audio", f"{name}_{idx}.wav"))
            (train if idx < 20 else test)[cls].append((mod, toks))
    return train, test


TRAIN, TEST = build_data()


def make_batch(n, gen):
    x1s, x2s, ys = [], [], []
    for _ in range(n):
        perm = torch.randperm(6, generator=gen).tolist()
        s1 = [WRITE]
        for cls in range(6):
            mod, toks = TRAIN[cls][int(torch.randint(0, len(TRAIN[cls]), (1,), generator=gen))]
            s1 += [mod] + toks + [LB + perm[cls]]
        qcls = int(torch.randint(0, 6, (1,), generator=gen))
        mod, toks = TEST[qcls][int(torch.randint(0, len(TEST[qcls]), (1,), generator=gen))]
        x1s.append(s1); x2s.append([QUERY, mod] + toks); ys.append(LB + perm[qcls])
    L1 = max(len(a) for a in x1s); L2 = max(len(a) for a in x2s)
    X1 = torch.full((n, L1), PAD, dtype=torch.long); X2 = torch.full((n, L2), PAD, dtype=torch.long)
    for i, (a, b) in enumerate(zip(x1s, x2s)):
        X1[i, :len(a)] = torch.tensor(a); X2[i, :len(b)] = torch.tensor(b)
    return X1, X2, torch.tensor(ys, dtype=torch.long)


def concat_context(X1, X2):
    out = []
    for a, b in zip(X1, X2):
        la = int((a != PAD).sum()); lb = int((b != PAD).sum())
        out.append(torch.cat([a[:la], b[:lb]], 0))
    L = max(x.numel() for x in out)
    X = torch.full((len(out), L), PAD, dtype=torch.long)
    for i, x in enumerate(out): X[i, :x.numel()] = x
    return X


def forward_context(model, X):
    h = model.tok(X) + model.pos(torch.arange(X.shape[1], device=X.device))[None]
    for block in model.blocks:
        h, _ = block(h, None, use_mem=False, use_delta=False)
    mask = (X != PAD); last = mask.float().cumsum(1).argmax(1)
    return model.head(h[torch.arange(h.shape[0], device=h.device), last])


@torch.no_grad()
def evaluate(model, device, seed=9999, n=512):
    model.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = make_batch(64, g); X = concat_context(X1, X2).to(device); Y = Y.to(device)
        pred = forward_context(model, X).argmax(-1); ok += int((pred == Y).sum())
    return round(ok / n, 4)


def oracle_nn(n=512):
    g = torch.Generator().manual_seed(9999); ok = 0
    for _ in range(n):
        qcls = int(torch.randint(0, 6, (1,), generator=g))
        ex = []
        for c in range(6):
            _, toks = TRAIN[c][int(torch.randint(0, len(TRAIN[c]), (1,), generator=g))]
            ex.append(np.array(toks, dtype=np.float32))
        _, qt = TEST[qcls][int(torch.randint(0, len(TEST[qcls]), (1,), generator=g))]
        qv = np.array(qt, dtype=np.float32)
        d = [float(np.mean(np.abs(qv - e))) for e in ex]
        ok += int(int(np.argmin(d)) == qcls)
    return round(ok / n, 4)


def train(seed, device):
    torch.manual_seed(seed)
    model = DM.DLMPAModel().to(device)
    for p in model.parameters(): p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = make_batch(BATCH, g)
        X = concat_context(X1, X2).to(device); Y = Y.to(device)
        loss = F.cross_entropy(forward_context(model, X), Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("context2", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(model, device)
    return {"variant": "context_v2", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    nn_acc = oracle_nn()
    res = {"note": "DLMPA-R10 fixed raw tokenization (orientation + fine frequency) + context baseline; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R10-预注册-20261221.md", "device": str(device),
           "oracle_nn": nn_acc, "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    print("ORACLE_NN", nn_acc, flush=True)
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(nn_acc >= .90 and all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"oracle_nn": nn_acc, "runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
