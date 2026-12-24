# -*- coding: utf-8 -*-
"""DLMPA-R8: M-only (no fast ΔW) on R7b raw-asset 6-class randomized-label few-shot task, 2000 steps.
Pre-registered: DLMPA-R8-预注册-20261221.md. Diagnostic; not full architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min as DM
import dlmpa_r7b_real as R7B

OUT = os.path.join(HERE, "dlmpa_r8_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 2000, 16, 1e-3


def train(seed, device):
    torch.manual_seed(seed)
    m = DM.DLMPAModel().to(device)
    m.use_mem = True; m.use_delta = False  # M-only，去掉 fast ΔW
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R7B.make_batch(BATCH, g)
        X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        _, mems = m.encode(X1)
        logits = m.answer(X2, mems, use_mem=True, use_delta=False)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("M-only", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = R7B.evaluate(m, device)
    return {"variant": "M_only", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R8 M-only, no fast ΔW, raw-asset 6-class randomized-label task, 2000 steps; diagnostic, not full architecture proof",
           "pre_registration": "DLMPA-R8-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
