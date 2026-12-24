# -*- coding: utf-8 -*-
"""l1_strict_mod3_nofast_diag.py: no-fast-weight (static field reader only) control
on strict target-not-in-field mod3 rule, 12 examples. Diagnostic only.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_rule_mod3_nex15_diag import make_task

HERE = os.path.dirname(os.path.abspath(__file__))


def batch_fast(g, n=16):
    xs, fs, ys = [], [], []
    for _ in range(n):
        q, f, y = make_task(g); xs.append(q); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 2000
    for step in range(steps):
        x, f, y = batch_fast(g); cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    ge = torch.Generator().manual_seed(20261251 + 777)
    xs, fs, ys = [], [], []
    for _ in range(256):
        q, f, y = make_task(ge); xs.append(q); fs.append(f); ys.append(y)
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = len(y)
    with torch.no_grad():
        for i in range(0, n, 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
    out = {"note": "STRICT mod3 rule, no-fast static field reader control, 12 examples; NOT L1 result",
           "steps": steps, "batch": 16, "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "candidate_acc": round(ok_a / n, 4),
           "baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_strict_mod3_nofast_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
