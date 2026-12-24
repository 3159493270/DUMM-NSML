# -*- coding: utf-8 -*-
"""DLMPA-R1: single-phase A learnability of slow low-rank ΔW (same DLMPA2 Mini block).
Pre-registered: DLMPA-R1-预注册-20261221.md. Toy; not full architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dlmpa_min2 as M

OUT = os.path.join(HERE, "dlmpa_r1_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 150, 16, 1e-3


def run(seed, device):
    torch.manual_seed(seed)
    model = M.DLMPA2Model().to(device)
    M.freeze_base(model)
    model.train()
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=LR)
    g = torch.Generator().manual_seed(seed + 7)
    mapping = torch.randperm(4, generator=torch.Generator().manual_seed(seed + 200)).tolist()
    losses = []
    for step in range(STEPS):
        X, Y = M.make_batch([mapping], [M.PHASES[0]], BATCH, g)
        X = X.to(device); Y = Y.to(device)
        loss = F.cross_entropy(model(X), Y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(round(float(loss.detach().cpu()), 4))
    acc = M.eval_phase(model, M.PHASES[0], mapping, device)
    return {"seed": seed, "mapping": mapping, "acc": acc,
            "loss_start": losses[0], "loss_mid": losses[len(losses) // 2], "loss_end": losses[-1],
            "loss_tail_mean": round(sum(losses[-20:]) / 20, 4)}


def main():
    device = torch.device("cpu")  # DML backward bug in slow-delta path (see DLMPA-min2 result)
    res = {"note": "DLMPA-R1 single-phase A slow-delta learnability; toy; not full architecture proof",
           "pre_registration": "DLMPA-R1-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = run(s, device); res["runs"].append(r)
        print("DONE", s, {"acc": r["acc"], "loss_end": r["loss_end"]}, flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= 0.75 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
