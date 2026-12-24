# -*- coding: utf-8 -*-
"""DLMPA-R21: R18 two-slot label-slot content check + R17-style label probe.
Check R18 encode label slots vs independently computed label-position hidden; then probe M[:,1::2] -> 6 classes.
Pre-registered: DLMPA-R21-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r18_twoslot as R18

OUT = os.path.join(HERE, "dlmpa_r21_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 1000, 16, 1e-4
V, D = R18.V, R18.D
LB = R18.DM.LB; PAD = R18.DM.PAD


def label_pos(ids):
    B, T = ids.shape; pos = torch.empty(B, 6, dtype=torch.long)
    for i in range(B):
        ps = [j for j, t in enumerate(ids[i].tolist()) if 240 <= int(t) <= 245]
        if len(ps) != 6: raise RuntimeError(ps)
        pos[i] = torch.tensor(ps)
    return pos


def check_consistency(model, ids):
    # independent forward to get h at label positions; compare to R18 encode label slots
    pos = label_pos(ids.detach().cpu()).to(ids.device)
    h = model.tok(ids) + model.pos(torch.arange(ids.shape[1], device=ids.device))[None]
    for b in model.blocks:
        h, _ = b(h, None, use_mem=False, use_delta=False, write=False)
    ar = torch.arange(ids.shape[0], device=ids.device)
    hlabel = h[ar.unsqueeze(1), pos]  # [B,6,D]
    M = model.encode(ids)[-1]
    slots = M[:, 1::2, :]  # [B,6,D]
    return float((hlabel - slots).abs().max().detach().cpu())


@torch.no_grad()
def evaluate(model, head, device, seed=9999, n=512):
    model.eval(); head.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R18.R10.make_batch(64, g)
        pos = label_pos(X1); y = torch.gather(X1, 1, pos) - 240
        X1 = X1.to(device); y = y.to(device)
        M = model.encode(X1)[-1]; slots = M[:, 1::2, :]
        pred = head(slots).argmax(-1)
        ok += int((pred == y).sum())
    return round(ok / (6 * n), 4)


def train(seed, device):
    torch.manual_seed(seed)
    model = R18.SlotModel().to(device)
    head = nn.Linear(D, 6).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    maxdiff = check_consistency(model, R18.R10.make_batch(16, torch.Generator().manual_seed(seed))[0].to(device))
    for step in range(STEPS):
        X1, X2, Y = R18.R10.make_batch(BATCH, g)
        pos = label_pos(X1); y = torch.gather(X1, 1, pos) - 240
        X1 = X1.to(device); y = y.to(device)
        M = model.encode(X1)[-1]; slots = M[:, 1::2, :]
        loss = F.cross_entropy(head(slots).reshape(-1, 6), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print("r21_probe", seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(model, head, device)
    return {"variant": "r18_label_slot_probe", "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "max_abs_diff_vs_independent_h": maxdiff, "elapsed_s": round(time.time() - t0, 1)}


def main():
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R21 R18 label-slot consistency + R17-style probe; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R21-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = train(s, device); res["runs"].append(r)
        print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    res["passed_prereg"] = bool(all(r["acc"] >= .80 for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
