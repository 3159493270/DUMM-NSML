# -*- coding: utf-8 -*-
"""l1_rule_cond_full.py: 3-seed full for non-oracle conditional rule induction.
Rule: k in {1,2}; even x -> x+k; odd x -> x-k (mod16). 12 examples; target not in field.
CPU only; prereg v1; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_induction_fastweight_diag import FastInductionL1
from l1_rule_induction_diag import V16

HERE = os.path.dirname(os.path.abspath(__file__))
NEX = 12; SEEDS = [20261251, 20261252, 20261253]; STEPS = 2000


def f(x, k):
    return (x + k) % 16 if x % 2 == 0 else (x - k) % 16


def gen_task(g):
    k = int(torch.randint(1, 9, (1,), generator=g).item())
    xs = torch.randperm(V16, generator=g)[:NEX + 1].tolist()
    ex = xs[:NEX]; q = int(xs[NEX])
    field = []
    for x in ex: field += [int(x), f(int(x), k)]
    return field + [q], f(q, k)


def batch_ctx(g, n=16):
    xs, ys = [], []
    for _ in range(n):
        x, y = gen_task(g); xs.append(x); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def batch_fast(g, n=16):
    xs, fs, ys = [], [], []
    for _ in range(n):
        x, y = gen_task(g); xs.append([x[-1]]); fs.append(list(x[:-1])); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def one(seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    ctx = MatchedBaseline(); fast = FastInductionL1(); base = MatchedBaseline()
    oc = torch.optim.Adam(ctx.parameters(), lr=5e-4); of = torch.optim.Adam(fast.parameters(), lr=5e-4); ob = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        x, y = batch_ctx(g)
        ctx.train(); lg = ctx(x, None)[:, -1, :]; loss = F.cross_entropy(lg, y)
        oc.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ctx.parameters(), 1.0); oc.step()
        x, fld, y = batch_fast(g)
        fast.train(); base.train()
        lf = fast(x, fld, use_pos_query=False)[:, -1, :]; lossf = F.cross_entropy(lf, y)
        of.zero_grad(); lossf.backward(); torch.nn.utils.clip_grad_norm_(fast.parameters(), 1.0); of.step()
        lb = base(x, None)[:, -1, :]; lossb = F.cross_entropy(lb, y)
        ob.zero_grad(); lossb.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); ob.step()
    ge = torch.Generator().manual_seed(seed + 777)
    ev = [gen_task(ge) for _ in range(256)]
    xc = torch.tensor([e[0] for e in ev], dtype=torch.long); y = torch.tensor([e[1] for e in ev], dtype=torch.long)
    xf = torch.tensor([[e[0][-1]] for e in ev], dtype=torch.long); ff = torch.tensor([e[0][:-1] for e in ev], dtype=torch.long)
    ctx.eval(); fast.eval(); base.eval(); ok_c = ok_f = ok_b = ok_e = 0; n = len(y)
    with torch.no_grad():
        for i in range(0, n, 32):
            ok_c += int((ctx(xc[i:i+32], None)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
            ok_f += int((fast(xf[i:i+32], ff[i:i+32], use_pos_query=False)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
            ok_b += int((base(xf[i:i+32], None)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
            ok_e += int((fast(xf[i:i+32], None, use_pos_query=False)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1),
            "params": {"context": sum(p.numel() for p in ctx.parameters()), "fast": sum(p.numel() for p in fast.parameters()), "query_baseline": sum(p.numel() for p in base.parameters())},
            "context_acc": round(ok_c / n, 4), "fast_acc": round(ok_f / n, 4),
            "query_baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_e / n, 4),
            "fast_gate_sigmoid": round(float(torch.sigmoid(fast.fast_gate)), 4), "n": n}


def main():
    out = {"note": "non-oracle conditional rule induction 3 seeds full; NOT full L1/T3; CPU only",
           "pre_registration": "L1-6.8M-rule-cond-k8-预注册-v1-20261222.md", "steps": STEPS, "runs": []}
    for s in SEEDS:
        r = one(s); out["runs"].append(r); print(r, flush=True)
    def mean(k): return round(sum(r[k] for r in out["runs"]) / len(out["runs"]), 4)
    out["means"] = {k: mean(k) for k in ("context_acc", "fast_acc", "query_baseline_acc", "field_empty_acc")}
    am, cm, bm, em = out["means"]["fast_acc"], out["means"]["context_acc"], out["means"]["query_baseline_acc"], out["means"]["field_empty_acc"]
    crit = {"A_mean_ge_.70": am >= .70, "B_query_mean_le_.30": bm <= .30, "C_field_empty_mean_le_.30": em <= .30,
            "A_minus_C_ge_.40": (am - em) >= .40, "A_minus_context_ge_.15": (am - cm) >= .15}
    out["criteria"] = crit; out["passed_prereg"] = bool(all(crit.values())); out["formal_l1_pass_claimed"] = False; out["t3_locked"] = True
    open(os.path.join(HERE, "l1_rule_cond_k8_full_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["means"], "CRITERIA", crit, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()


