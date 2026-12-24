# -*- coding: utf-8 -*-
"""l1_strict_cond_k2_diag.py: STRICT non-oracle (target not in field) conditional
parity rule x even -> x+k, odd -> x-k, k in {1..8}, 12 examples. Diagnostic only.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_rule_cond_k8_nex15_parityfast_diag import FastParityL1
from l1_rule_induction_diag import V16

HERE = os.path.dirname(os.path.abspath(__file__))
NEX = 12; STEPS = 2000


def f(x, k):
    return (x + k) % 16 if x % 2 == 0 else (x - k) % 16


def make_task(g):
    k = int(torch.randint(1, 9, (1,), generator=g).item())
    q = int(torch.randint(0, 16, (1,), generator=g).item())
    target = f(q, k)
    bad = {q, target}
    for x in range(16):
        if f(x, k) == target:
            bad.add(x)
    pool = [x for x in range(16) if x not in bad]
    idx = torch.randperm(len(pool), generator=g)[:NEX].tolist()
    ex = [pool[i] for i in idx]
    field = []
    for x in ex:
        field += [int(x), int(f(x, k))]
    assert target not in field
    return [q], field, target


def batch_ctx(g, n=16):
    xs, ys = [], []
    for _ in range(n):
        q, fl, y = make_task(g); xs.append(fl + q); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def batch_fast(g, n=16):
    xs, fs, ys = [], [], []
    for _ in range(n):
        q, fl, y = make_task(g); xs.append(q); fs.append(fl); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    fast = FastParityL1(); ctx = MatchedBaseline(); base = MatchedBaseline()
    of = torch.optim.Adam(fast.parameters(), lr=5e-4); oc = torch.optim.Adam(ctx.parameters(), lr=5e-4); ob = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        x, y = batch_ctx(g)
        ctx.train(); lg = ctx(x, None)[:, -1, :]; loss = F.cross_entropy(lg, y)
        oc.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ctx.parameters(), 1.0); oc.step()
        x, fl, y = batch_fast(g)
        fast.train(); base.train()
        lf = fast(x, fl, use_pos_query=False)[:, -1, :]; lossf = F.cross_entropy(lf, y)
        of.zero_grad(); lossf.backward(); torch.nn.utils.clip_grad_norm_(fast.parameters(), 1.0); of.step()
        lb = base(x, None)[:, -1, :]; lossb = F.cross_entropy(lb, y)
        ob.zero_grad(); lossb.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); ob.step()
    ge = torch.Generator().manual_seed(20261251 + 777)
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
    out = {"note": "STRICT non-oracle conditional parity rule, k in {1..8}, 12 examples; target not in field; NOT L1 result",
           "steps": STEPS, "batch": 16, "params": {"fast": sum(p.numel() for p in fast.parameters()), "context": sum(p.numel() for p in ctx.parameters()), "query_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "fast_acc": round(ok_f / n, 4), "context_acc": round(ok_c / n, 4),
           "query_baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_e / n, 4),
           "fast_gate_sigmoid": round(float(torch.sigmoid(fast.fast_gate)), 4), "n": n}
    open(os.path.join(HERE, "l1_strict_cond_k8_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()


