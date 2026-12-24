# -*- coding: utf-8 -*-
"""DLMPA-R35: minimal ablation on R34 combined model:
attention_only (qkv/out + slow) vs read_only (mq..mg + slow); all other base frozen.
R10 raw-asset 6-class randomized-label task; 1000 steps; 3 seeds; CPU.
Pre-registered: DLMPA-R35-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r32_ffnslow as R32

OUT = os.path.join(HERE, "dlmpa_r35_results.json")
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["attention_only", "read_only"]
STEPS, BATCH, LR = 1000, 16, 1e-3
KEYS = {"attention_only": ("qkv", "out"), "read_only": ("mq", "mk", "mv", "mo", "mg")}


def set_trainable(m, variant):
    for n, p in m.named_parameters():
        p.requires_grad = ("slow" in n) or any(f".{k}." in n for k in KEYS[variant])


@torch.no_grad()
def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R32.R18.R10.make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        pred = m.answer(X2, mems, use_mem=True, use_delta=False).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train(variant, seed, device):
    torch.manual_seed(seed)
    m = R32.CombinedModel().to(device)
    set_trainable(m, variant); m.train()
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R32.R18.R10.make_batch(BATCH, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        loss = F.cross_entropy(m.answer(X2, mems, use_mem=True, use_delta=False), Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print(variant, seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": variant, "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "trainable_params": sum(p.numel() for p in trainable), "elapsed_s": round(time.time() - t0, 1)}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-R35 attention-only vs read-only ablation with slow FFN/head; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R35-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS,
           "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        for s in SEEDS:
            r = train(v, s, device); res["runs"][v].append(r)
            print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    rows = []
    for v in VARIANTS:
        accs = [r["acc"] for r in res["runs"][v]]
        rows.append({"variant": v, "accs": accs, "mean": round(sum(accs) / len(accs), 4),
                     "passed": all(a >= .80 for a in accs)})
    res["summary"] = rows
    res["passed_prereg"] = bool(any(r["passed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"summary": rows}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
