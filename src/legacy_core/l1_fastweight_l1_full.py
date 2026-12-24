# -*- coding: utf-8 -*-
"""l1_fastweight_l1_full.py: 3-seed full for 6.8M L1 + Hebbian fast-weight multi-card FPR.
CPU only; prereg: L1-6.8M-fastweight-多卡-预注册-v1-20261222.md; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fastweight_l1_diag import FastWeightL1, load, batch, FLEN
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]; STEPS = 2000


def one(seed, tr, dv):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    cand = FastWeightL1(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        x, f, y = batch(tr, g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=True)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    xs, fs, ys = [], [], []
    for k in range(240):
        idx = [int(torch.randint(0, len(dv), (1,), generator=g).item()) for _ in range(3)]
        field = []
        for i in idx: field += list(dv[i])
        p = int(torch.randint(0, FLEN, (1,), generator=g).item())
        xs.append([p]); fs.append(field); ys.append(int(field[p]))
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=True)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=True)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1),
            "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
            "fast_gate_sigmoid": round(float(torch.sigmoid(cand.fast_gate)), 4),
            "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
            "field_empty_acc": round(ok_c / n, 4), "n": n}


def main():
    tr, dv = load(); out = {"note": "6.8M L1 + fast weight multi-card FPR 3 seeds full; NOT full L1/T3; CPU only",
                            "pre_registration": "L1-6.8M-fastweight-多卡-预注册-v1-20261222.md", "steps": STEPS, "runs": []}
    for s in SEEDS:
        r = one(s, tr, dv); out["runs"].append(r); print(r, flush=True)
    def mean(k): return round(sum(x[k] for x in out["runs"]) / len(out["runs"]), 4)
    out["means"] = {k: mean(k) for k in ("candidate_acc", "baseline_acc", "field_empty_acc")}
    am, bm, cm = out["means"]["candidate_acc"], out["means"]["baseline_acc"], out["means"]["field_empty_acc"]
    crit = {"A_mean_ge_.95": am >= .95, "B_mean_le_.30": bm <= .30, "C_mean_le_.10": cm <= .10, "A_minus_C_ge_.85": (am - cm) >= .85}
    out["criteria"] = crit; out["passed_prereg"] = bool(all(crit.values()))
    out["formal_l1_pass_claimed"] = False; out["t3_locked"] = True
    open(os.path.join(HERE, "l1_fastweight_l1_full_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["means"], "CRITERIA", crit, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()
