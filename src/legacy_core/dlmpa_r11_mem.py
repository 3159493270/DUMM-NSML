# -*- coding: utf-8 -*-
"""DLMPA-R11: M-only / full / no_mem on R10 fixed raw tokens, 6-class randomized-label task.
Pre-registered: DLMPA-R11-预注册-20261221.md. Fast path toy; not full architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min as DM
import dlmpa_r10_context as R10

OUT = os.path.join(HERE, "dlmpa_r11_results.json")
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["full", "no_delta", "no_mem"]
STEPS, BATCH, LR = 2000, 16, 1e-3


@torch.no_grad()
def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R10.make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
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
        X1, X2, Y = R10.make_batch(BATCH, g)
        X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        _, mems = m.encode(X1)
        logits = m.answer(X2, mems, use_mem=m.use_mem, use_delta=m.use_delta)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print(variant, seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": variant, "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R11 fixed raw tokens; M-only/full/no_mem; 6-class randomized-label few-shot; fast path toy; not full architecture proof",
           "pre_registration": "DLMPA-R11-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": {v: [] for v in VARIANTS}}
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
