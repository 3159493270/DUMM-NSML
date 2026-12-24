# -*- coding: utf-8 -*-
"""DLMPA-R28: one-slot K=6 fixed memory, 500 steps, new seeds to find a stable .35-.95 band.
Non-inplace stack write; same R10 raw-asset task; DML.
Pre-registered: DLMPA-R28-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r18_twoslot as R18

OUT = os.path.join(HERE, "dlmpa_r28_results.json")
SEEDS = [20261227, 20261228, 20261229]
VARIANTS = ["slot", "slot_delta"]
STEPS, BATCH, LR, K = 500, 16, 1e-3, 6
R18.K = K  # SlotBlock/memory read use module-global K


class OneSlotModel(R18.SlotModel):
    def encode(self, ids):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        B, T = ids.shape
        seg_cpu = torch.full((B, T), -1, dtype=torch.long)
        for bi in range(B):
            cur = -1
            for ti, tok in enumerate(ids[bi].detach().cpu().tolist()):
                if tok in (300, 301): cur += 1
                if cur >= 0 and tok != R18.DM.PAD: seg_cpu[bi, ti] = cur
        seg = seg_cpu.to(ids.device)
        mems = []
        for b in self.blocks:
            h, _ = b(h, None, use_mem=False, use_delta=False, write=False)
            parts = []
            for k in range(6):
                mask = (seg == k).float().unsqueeze(-1)
                denom = mask.sum(1).clamp_min(1.0)
                parts.append((h * mask).sum(1) / denom)  # one mean slot per example
            mems.append(torch.stack(parts, dim=1))       # [B,6,D], non-inplace
        return mems


@torch.no_grad()
def evaluate(m, device, seed=9999, n=512):
    m.eval(); g = torch.Generator().manual_seed(seed); ok = 0
    for _ in range(0, n, 64):
        X1, X2, Y = R18.R10.make_batch(64, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        pred = m.answer(X2, mems, use_mem=True, use_delta=m.use_delta).argmax(-1)
        ok += int((pred == Y).sum())
    return round(ok / n, 4)


def train(seed, device):
    torch.manual_seed(seed)
    m = OneSlotModel().to(device); m.use_mem = True; m.use_delta = (variant == "slot_delta")
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time(); losses = []
    for step in range(STEPS):
        X1, X2, Y = R18.R10.make_batch(BATCH, g); X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
        mems = m.encode(X1)
        logits = m.answer(X2, mems, use_mem=True, use_delta=m.use_delta)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        if step % 500 == 0: print(variant, seed, "step", step, "loss", round(losses[-1], 4), flush=True)
    acc = evaluate(m, device)
    return {"variant": variant, "seed": seed, "acc": acc, "loss_last": round(losses[-1], 4),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    global variant
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception as ex:
        device = torch.device("cpu"); print("CPU fallback:", ex, flush=True)
    res = {"note": "DLMPA-R28 one-slot K=6, 500 steps, new seeds; slot vs slot_delta; raw-asset task; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R28-预注册-20261221.md", "device": str(device),
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        variant = v
        for s in SEEDS:
            r = train(s, device); res["runs"][v].append(r)
            print("DONE", json.dumps(r, ensure_ascii=False), flush=True)
    rows = []
    valid_deltas = []
    for i, s in enumerate(SEEDS):
        sl = res["runs"]["slot"][i]["acc"]; sd = res["runs"]["slot_delta"][i]["acc"]
        valid = (0.35 <= sl <= 0.95)
        delta = round(sd - sl, 4)
        if valid: valid_deltas.append(delta)
        rows.append({"seed": s, "slot": sl, "slot_delta": sd, "delta_minus_slot": delta,
                     "valid_slot_band": bool(valid), "passed_seed": bool(valid and delta >= 0.10)})
    res["gate_rows"] = rows
    res["valid_seeds"] = len(valid_deltas)
    res["mean_valid_delta"] = round(sum(valid_deltas) / len(valid_deltas), 4) if valid_deltas else None
    res["inconclusive"] = bool(len(valid_deltas) < 2)
    res["passed_prereg"] = bool((not res["inconclusive"]) and all(r["passed_seed"] for r in rows if r["valid_slot_band"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "valid_seeds": res["valid_seeds"],
                                "mean_valid_delta": res["mean_valid_delta"],
                                "inconclusive": res["inconclusive"],
                                "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
