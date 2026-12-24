# -*- coding: utf-8 -*-
"""DLMPA-R20: direct slot read (bypass query->slot cross-attention).
R18 two-slot K=12 memory; take M[:, 2*qcls+1] (label slot) by oracle class index; linear head -> label.
Pre-registered: DLMPA-R20-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r18_twoslot as R18
import dlmpa_r19_oracle_read as R19

OUT = os.path.join(HERE, "dlmpa_r20_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 1000, 16, 1e-4
V, D = R18.V, R18.D
LB = R18.DM.LB; WRITE, QUERY, PAD = R18.DM.WRITE, R18.DM.QUERY, R18.DM.PAD


def make_batch(n, gen):
    # R19 make_batch: stage2 是 [QUERY, 400+qcls] 的 oracle 类别索引
    return R19.make_batch(n, gen)


@torch.no_grad()
def evaluate(model, head, device, seed=9999, n=512):
    model.eval(); head.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = make_batch(64, g)
        qcls = (X2[:, 1] - 400).long()
        X1 = X1.to(device); qcls = qcls.to(device); Y = Y.to(device)
        M = model.encode(X1)[-1]
        sel = F.one_hot((2 * qcls + 1).cpu(), num_classes=M.shape[1]).float().unsqueeze(-1).to(M.device)
        slot = (M * sel).sum(1)
        pred = head(slot).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train(seed, device):
    torch.manual_seed(seed)
    model = R18.SlotModel().to(device)
    head = nn.Linear(D, V).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = make_batch(BATCH, g)
        qcls = (X2[:, 1] - 400).long()
        X1 = X1.to(device); qcls = qcls.to(device); Y = Y.to(device)
        M = model.encode(X1)[-1]
        sel = F.one_hot((2 * qcls + 1).cpu(), num_classes=M.shape[1]).float().unsqueeze(-1).to(M.device)
        slot = (M * sel).sum(1)
        loss = F.cross_entropy(head(slot), Y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("direct_slot", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(model, head, device)
    return {"variant": "direct_slot", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R20 direct slot read by oracle class index, bypass cross-attention; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R20-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
