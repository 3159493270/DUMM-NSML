# -*- coding: utf-8 -*-
"""l1_strict_byte_k2_hybrid_diag.py: strict byte k in {1,2} rule, hybrid
(context + fast-weight field), V=261, 12 examples. Diagnostic only.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_strict_k4_hybrid_diag import ContextFieldL1
from l1_strict_byte_k2_diag import make_task

HERE = os.path.dirname(os.path.abspath(__file__))


def batch(g, n=16):
    xs, fs, ys = [], [], []
    for _ in range(n):
        q, f, y = make_task(g); xs.append(f + q); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    hyb = ContextFieldL1(); ctx = MatchedBaseline(); base = MatchedBaseline()
    oh = torch.optim.Adam(hyb.parameters(), lr=5e-4); oc = torch.optim.Adam(ctx.parameters(), lr=5e-4); ob = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 2000
    for step in range(steps):
        x, f, y = batch(g); hyb.train(); ctx.train(); base.train()
        lh = hyb(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lh, y)
        oh.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(hyb.parameters(), 1.0); oh.step()
        lc = ctx(x, None)[:, -1, :]; loss_c = F.cross_entropy(lc, y)
        oc.zero_grad(); loss_c.backward(); torch.nn.utils.clip_grad_norm_(ctx.parameters(), 1.0); oc.step()
        lb = base(x[:, -1:], None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        ob.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); ob.step()
    ge = torch.Generator().manual_seed(20261251 + 777)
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
    out = {"note": "STRICT byte k2 rule, hybrid context+fast field, V=261, 12 examples; NOT L1 result",
           "steps": steps, "batch": 16, "params": {"hybrid": sum(p.numel() for p in hyb.parameters()), "context": sum(p.numel() for p in ctx.parameters()), "query_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "hybrid_acc": round(ok_h / n, 4), "context_acc": round(ok_c / n, 4),
           "query_baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_e / n, 4),
           "fast_gate_sigmoid": round(float(torch.sigmoid(hyb.fast_gate)), 4), "n": n}
    open(os.path.join(HERE, "l1_strict_byte_k2_hybrid_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
