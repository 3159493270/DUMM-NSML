# -*- coding: utf-8 -*-
"""DLMPA-R34: fixed two-slot memory + slow FFN/head, unfreeze ONLY attention (qkv/out) + memory read
(mq/mk/mv/mo/mg) + slow adapters; all other base params frozen. R10 raw-asset 6-class task; 1000 steps; 3 seeds; CPU.
Pre-registered: DLMPA-R34-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r32_ffnslow as R32

OUT = os.path.join(HERE, "dlmpa_r34_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 1000, 16, 1e-3
UNFREEZE_KEYS = ("qkv", "out", "mq", "mk", "mv", "mo", "mg")


def set_trainable(m):
    for n, p in m.named_parameters():
        p.requires_grad = ("slow" in n) or any(f".{k}." in n for k in UNFREEZE_KEYS)


@torch.no_grad()
def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R32.R18.R10.make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        pred = m.answer(X2, mems, use_mem=True, use_delta=False).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train(seed, device):
    torch.manual_seed(seed)
    m = R32.CombinedModel().to(device)
    set_trainable(m); m.train()
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R32.R18.R10.make_batch(BATCH, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        loss = F.cross_entropy(m.answer(X2, mems, use_mem=True, use_delta=False), Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("minunfreeze", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": "combined_min_unfreeze", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "trainable_params": sum(p.numel() for p in trainable), "elapsed_s": round(time.time() - t0, 1)}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-R34 fixed two-slot + slow FFN/head, unfreeze attention qkv/out + memory read mq..mg only; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R34-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
