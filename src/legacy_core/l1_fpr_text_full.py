# -*- coding: utf-8 -*-
"""l1_fpr_text_full.py: L1 FPR text full 3 seeds (v2 prereg). CPU only; one shot.
NOT full L1 / not T3; text dev is same-source.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_mask_task import seqs

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]
STEPS = 1000
BATCH = 16


def one(seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    tr, dv = seqs("text")
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256); base.field_reader = None
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        idx = torch.randint(0, len(tr), (BATCH,), generator=g)
        fs = torch.tensor([tr[int(i)] for i in idx], dtype=torch.long)
        pos = torch.randint(1, fs.size(1) - 1, (BATCH,), generator=g)
        x = pos.unsqueeze(1); y = fs[torch.arange(BATCH), pos]
        cand.train(); base.train()
        lg = cand(x, fs, use_pos_query=True)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    xs, fs, ys = [], [], []
    for s in dv:
        for p in range(1, len(s) - 1):
            xs.append([p]); fs.append(s); ys.append(int(s[p]))
    xs = torch.tensor(xs, dtype=torch.long); fs = torch.tensor(fs, dtype=torch.long); ys = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; ce_a = ce_b = ce_c = 0.0; n = 0
    with torch.no_grad():
        for i in range(0, len(xs), 32):
            x = xs[i:i+32]; f = fs[i:i+32]; y = ys[i:i+32]
            la = cand(x, f, use_pos_query=True)[:, -1, :]
            lb = base(x, None)[:, -1, :]
            lc = cand(x, None)[:, -1, :]
            ok_a += int((la.argmax(-1) == y).sum()); ok_b += int((lb.argmax(-1) == y).sum()); ok_c += int((lc.argmax(-1) == y).sum())
            ce_a += float(F.cross_entropy(la, y)) * len(y); ce_b += float(F.cross_entropy(lb, y)) * len(y); ce_c += float(F.cross_entropy(lc, y)) * len(y)
            n += len(y)
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
            "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_c / n, 4),
            "candidate_ce": round(ce_a / n, 4), "baseline_ce": round(ce_b / n, 4), "field_empty_ce": round(ce_c / n, 4), "n": n}


def main():
    out = {"note": "L1 FPR text full 3 seeds per v2 prereg; text dev same-source; NOT full L1/T3; CPU only",
           "pre_registration": "L1-6.8M-FPR-v2-文本预注册-20261222.md", "steps": STEPS, "batch": BATCH, "runs": []}
    for s in SEEDS:
        r = one(s); out["runs"].append(r); print(r, flush=True)
    def mean(k): return round(sum(r[k] for r in out["runs"]) / len(out["runs"]), 4)
    out["means"] = {k: mean(k) for k in ("candidate_acc", "baseline_acc", "field_empty_acc", "candidate_ce", "baseline_ce", "field_empty_ce")}
    am, bm, cm = out["means"]["candidate_acc"], out["means"]["baseline_acc"], out["means"]["field_empty_acc"]
    criteria = {"A_mean_ge_.75": am >= .75, "B_mean_le_.30": bm <= .30, "C_mean_le_.30": cm <= .30,
                "A_minus_C_ge_.40": (am - cm) >= .40, "A_minus_B_ge_.40": (am - bm) >= .40}
    out["criteria"] = criteria
    out["passed_prereg"] = bool(all(criteria.values()))
    out["formal_l1_pass_claimed"] = False
    out["t3_locked"] = True
    out["note_pass"] = "L1 FPR text same-source only; not full L1; not T3; no AGI/大模型/世界唯一; no release/comments"
    open(os.path.join(HERE, "l1_fpr_text_full_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["means"], "CRITERIA", criteria, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()
