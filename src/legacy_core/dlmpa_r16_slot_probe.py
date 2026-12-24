# -*- coding: utf-8 -*-
"""DLMPA-R16: slot-label write probe (can the K=6 segmented slots store labels?).
Uses R15 SlotModel (K=6 segmented mean write); no query; linear head decodes the 6 stage1 labels.
Pre-registered: DLMPA-R16-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r15_segments as R15

OUT = os.path.join(HERE, "dlmpa_r16_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 1000, 16, 1e-3
V, D = R15.V, R15.D


def labels_from_x1(X1):
    B, T = X1.shape
    out = torch.empty(B, 6, dtype=torch.long)
    for i in range(B):
        vals = [int(t) for t in X1[i].tolist() if 240 <= int(t) <= 245]
        if len(vals) != 6:
            raise RuntimeError(f"expected 6 labels, got {vals}")
        out[i] = torch.tensor(vals)
    return out


@torch.no_grad()
def evaluate(model, head, device, seed=9999, n=512):
    model.eval(); head.eval(); g = torch.Generator().manual_seed(seed); ok = 0; tot = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R15.R10.make_batch(64, g)
        # labels 必须在 CPU 上从 X1 解析；DML 上 .tolist() 可能同步/取值异常
        y = labels_from_x1(X1).to(device)
        X1 = X1.to(device)
        mems = model.encode(X1); M = mems[-1]
        pred = head(M).argmax(-1)
        ok += int((pred == y).sum()); tot += y.numel()
    return round(ok / tot, 4)


def train(seed, device):
    torch.manual_seed(seed)
    model = R15.SlotModel().to(device)
    head = nn.Linear(D, V).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R15.R10.make_batch(BATCH, g)
        # labels 先在 CPU 解析，再和 X1 一起搬到设备
        y = labels_from_x1(X1).to(device)
        X1 = X1.to(device)
        M = model.encode(X1)[-1]
        logits = head(M)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("slot_probe", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(model, head, device)
    return {"variant": "slot_label_probe", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R16 slot-label write probe; R15 K=6 segmented mean slots; no query; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R16-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
