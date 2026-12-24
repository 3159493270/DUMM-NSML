# -*- coding: utf-8 -*-
"""l1_strict_k2_full.py: 3-seed full for STRICT non-oracle (target not in field)
simple +k rule k in {1,2}, 8 examples. CPU only; prereg v1; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_rule_cond_k8_nex15_parityfast_diag import FastParityL1
from l1_strict_cond_k8_diag import make_task

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]; STEPS = 2000


def batch_ctx(g, n=16):
    xs, ys = [], []
    for _ in range(n):
        q, f, y = make_task(g); xs.append(f + q); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def batch_fast(g, n=16):
    xs, fs, ys = [], [], []
    for _ in range(n):
        q, f, y = make_task(g); xs.append(q); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def one(seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    fast = FastParityL1(); ctx = MatchedBaseline(); base = MatchedBaseline()
    of = torch.optim.Adam(fast.parameters(), lr=5e-4); oc = torch.optim.Adam(ctx.parameters(), lr=5e-4); ob = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        x, y = batch_ctx(g)
        ctx.train(); lg = ctx(x, None)[:, -1, :]; loss = F.cross_entropy(lg, y)
        oc.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ctx.parameters(), 1.0); oc.step()
        x, f, y = batch_fast(g)
        fast.train(); base.train()
        lf = fast(x, f, use_pos_query=False)[:, -1, :]; lossf = F.cross_entropy(lf, y)
        of.zero_grad(); lossf.backward(); torch.nn.utils.clip_grad_norm_(fast.parameters(), 1.0); of.step()
        lb = base(x, None)[:, -1, :]; lossb = F.cross_entropy(lb, y)
        ob.zero_grad(); lossb.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); ob.step()
    ge = torch.Generator().manual_seed(seed + 777)
    ev = [make_task(ge) for _ in range(256)]
    xc = torch.tensor([e[1] + e[0] for e in ev], dtype=torch.long); y = torch.tensor([e[2] for e in ev], dtype=torch.long)
    xf = torch.tensor([e[0] for e in ev], dtype=torch.long); ff = torch.tensor([e[1] for e in ev], dtype=torch.long)
    fast.eval(); ctx.eval(); base.eval(); ok_f = ok_c = ok_b = ok_e = 0; n = len(y)
    with torch.no_grad():
        for i in range(0, n, 32):
            ok_f += int((fast(xf[i:i+32], ff[i:i+32], use_pos_query=False)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
            ok_c += int((ctx(xc[i:i+32], None)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
            ok_b += int((base(xf[i:i+32], None)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
            ok_e += int((fast(xf[i:i+32], None, use_pos_query=False)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1),
            "params": {"fast": sum(p.numel() for p in fast.parameters()), "context": sum(p.numel() for p in ctx.parameters()), "query_baseline": sum(p.numel() for p in base.parameters())},
            "fast_acc": round(ok_f / n, 4), "context_acc": round(ok_c / n, 4),
            "query_baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_e / n, 4),
            "fast_gate_sigmoid": round(float(torch.sigmoid(fast.fast_gate)), 4), "n": n}


def main():
    out = {"note": "STRICT non-oracle (target not in field) conditional parity k in {1..8}, 12 examples, 3 seeds full; NOT full L1/T3; CPU only",
           "pre_registration": "L1-6.8M-strict-cond-k8-预注册-v1-20261222.md", "steps": STEPS, "runs": []}
    for s in SEEDS:
        r = one(s); out["runs"].append(r); print(r, flush=True)
    def mean(k): return round(sum(r[k] for r in out["runs"]) / len(out["runs"]), 4)
    out["means"] = {k: mean(k) for k in ("fast_acc", "context_acc", "query_baseline_acc", "field_empty_acc")}
    af, ac, ab, ae = out["means"]["fast_acc"], out["means"]["context_acc"], out["means"]["query_baseline_acc"], out["means"]["field_empty_acc"]
    crit = {"A_mean_ge_.95": af >= .95, "B_query_mean_le_.50": ab <= .50, "C_field_empty_mean_le_.50": ae <= .50, "A_minus_C_ge_.50": (af - ae) >= .50}
    out["criteria"] = crit; out["passed_prereg"] = bool(all(crit.values())); out["formal_l1_pass_claimed"] = False; out["t3_locked"] = True
    out["A_minus_context"] = round(af - ac, 4); out["context_higher"] = ac > af
    open(os.path.join(HERE, "l1_strict_cond_k8_full_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["means"], "CRITERIA", crit, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()



