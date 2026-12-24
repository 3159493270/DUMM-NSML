# -*- coding: utf-8 -*-
"""l1_strict_k4_hybrid_full.py: 3-seed full hybrid (context + fast field) for
strict target-not-in-field k4 simple rule. CPU only; prereg v1; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_strict_k4_hybrid_diag import ContextFieldL1
from l1_strict_k4_diag import make_task

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]; STEPS = 2000


def batch(g, n=16):
    xs, fs, ys = [], [], []
    for _ in range(n):
        q, f, y = make_task(g); xs.append(f + q); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def one(seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    hyb = ContextFieldL1(); ctx = MatchedBaseline(); base = MatchedBaseline()
    oh = torch.optim.Adam(hyb.parameters(), lr=5e-4); oc = torch.optim.Adam(ctx.parameters(), lr=5e-4); ob = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        x, f, y = batch(g); hyb.train(); ctx.train(); base.train()
        lh = hyb(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lh, y)
        oh.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(hyb.parameters(), 1.0); oh.step()
        lc = ctx(x, None)[:, -1, :]; loss_c = F.cross_entropy(lc, y)
        oc.zero_grad(); loss_c.backward(); torch.nn.utils.clip_grad_norm_(ctx.parameters(), 1.0); oc.step()
        lb = base(x[:, -1:], None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        ob.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); ob.step()
    ge = torch.Generator().manual_seed(seed + 777)
    ev = [make_task(ge) for _ in range(256)]
    x = torch.tensor([e[1] + e[0] for e in ev], dtype=torch.long)
    f = torch.tensor([e[1] for e in ev], dtype=torch.long)
    y = torch.tensor([e[2] for e in ev], dtype=torch.long)
    hyb.eval(); ctx.eval(); base.eval(); ok_h = ok_c = ok_b = ok_e = 0; n = len(y)
    with torch.no_grad():
        for i in range(0, n, 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_h += int((hyb(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((ctx(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx[:, -1:], None)[:, -1, :].argmax(-1) == yy).sum())
            ok_e += int((hyb(xx, None, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1),
            "params": {"hybrid": sum(p.numel() for p in hyb.parameters()), "context": sum(p.numel() for p in ctx.parameters()), "query_baseline": sum(p.numel() for p in base.parameters())},
            "hybrid_acc": round(ok_h / n, 4), "context_acc": round(ok_c / n, 4),
            "query_baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_e / n, 4),
            "fast_gate_sigmoid": round(float(torch.sigmoid(hyb.fast_gate)), 4), "n": n}


def main():
    out = {"note": "strict k4 simple rule, hybrid context+fast field, 3 seeds full; NOT full L1/T3; CPU only",
           "pre_registration": "L1-6.8M-strict-k4-hybrid-预注册-v1-20261222.md", "steps": STEPS, "runs": []}
    for s in SEEDS:
        r = one(s); out["runs"].append(r); print(r, flush=True)
    def mean(k): return round(sum(r[k] for r in out["runs"]) / len(out["runs"]), 4)
    out["means"] = {k: mean(k) for k in ("hybrid_acc", "context_acc", "query_baseline_acc", "field_empty_acc")}
    ah, ac, ab, ae = out["means"]["hybrid_acc"], out["means"]["context_acc"], out["means"]["query_baseline_acc"], out["means"]["field_empty_acc"]
    crit = {"A_mean_ge_.75": ah >= .75, "B_query_mean_le_.35": ab <= .35, "C_field_empty_mean_le_.80": ae <= .80, "A_minus_C_ge_.02": (ah - ae) >= .02}
    out["criteria"] = crit; out["passed_prereg"] = bool(all(crit.values())); out["formal_l1_pass_claimed"] = False; out["t3_locked"] = True
    out["A_minus_context"] = round(ah - ac, 4); out["context_higher"] = ac > ah
    open(os.path.join(HERE, "l1_strict_k4_hybrid_full_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["means"], "CRITERIA", crit, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()
