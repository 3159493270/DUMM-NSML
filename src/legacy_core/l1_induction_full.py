# -*- coding: utf-8 -*-
"""l1_induction_full.py: 3-seed full + static control for token induction (unique query -> next).
CPU only; prereg: L1-6.8M-induction-快权重-预注册-v1-20261222.md; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_induction_fastweight_diag import FastInductionL1, make_items, batch

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]; STEPS = 300


def build():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = make_items([c["tokens"] for c in d["train"]])
    dv = make_items([c["tokens"] for c in d["dev"]])
    return tr, dv


def run_one(kind, seed, tr, dv, ev):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    cand = FastInductionL1() if kind == "fast" else L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        x, f, y = batch(tr, g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    xs, fs, ys = [], [], []
    for q, f, y in ev:
        xs.append([q]); fs.append(f); ys.append(y)
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    r = {"kind": kind, "seed": seed, "elapsed_s": round(time.time() - t0, 1),
         "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
         "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
         "field_empty_acc": round(ok_c / n, 4), "n": n}
    if kind == "fast":
        r["fast_gate_sigmoid"] = round(float(torch.sigmoid(cand.fast_gate)), 4)
    return r


def main():
    tr, dv = build(); ev = dv[:256]
    out = {"note": "token induction 3 seeds full + static control; oracle; NOT full L1/T3; CPU only",
           "pre_registration": "L1-6.8M-induction-快权重-预注册-v1-20261222.md", "steps": STEPS,
           "train_items": len(tr), "dev_items": len(dv), "eval_items": len(ev), "runs": []}
    for kind in ("fast", "static"):
        for s in SEEDS:
            r = run_one(kind, s, tr, dv, ev); out["runs"].append(r); print(r, flush=True)
    for kind in ("fast", "static"):
        rs = [r for r in out["runs"] if r["kind"] == kind]
        out[f"{kind}_means"] = {"candidate_acc": round(sum(r["candidate_acc"] for r in rs) / len(rs), 4),
                                "baseline_acc": round(sum(r["baseline_acc"] for r in rs) / len(rs), 4),
                                "field_empty_acc": round(sum(r["field_empty_acc"] for r in rs) / len(rs), 4)}
    am, bm, cm = out["fast_means"]["candidate_acc"], out["fast_means"]["baseline_acc"], out["fast_means"]["field_empty_acc"]
    crit = {"A_mean_ge_.85": am >= .85, "B_mean_le_.30": bm <= .30, "C_mean_le_.20": cm <= .20, "A_minus_C_ge_.60": (am - cm) >= .60}
    out["criteria"] = crit; out["passed_prereg"] = bool(all(crit.values())); out["formal_l1_pass_claimed"] = False; out["t3_locked"] = True
    open(os.path.join(HERE, "l1_induction_full_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["fast_means"], "STATIC", out["static_means"], "CRITERIA", crit, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()
