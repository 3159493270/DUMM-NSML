# -*- coding: utf-8 -*-
"""l1_fpr_newbooks_matched.py: FPR on source-disjoint new-book Chinese text (红楼梦 held out).
3 seeds full; capacity-matched baseline; CPU only; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]; STEPS = 1000; BATCH = 16
TAG, EOS = 259, 260


def load():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [[TAG] + c["tokens"] + [EOS] for c in d["train"]]
    dv = [[TAG] + c["tokens"] + [EOS] for c in d["dev"]]
    return tr, dv


def one(seed, tr, dv):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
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
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(xs), 32):
            x = xs[i:i+32]; f = fs[i:i+32]; y = ys[i:i+32]
            ok_a += int((cand(x, f, use_pos_query=True)[:, -1, :].argmax(-1) == y).sum())
            ok_b += int((base(x, None)[:, -1, :].argmax(-1) == y).sum())
            ok_c += int((cand(x, None)[:, -1, :].argmax(-1) == y).sum()); n += len(y)
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1),
            "params": {"candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
            "candidate_acc": round(ok_a / n, 4), "matched_baseline_acc": round(ok_b / n, 4),
            "field_empty_acc": round(ok_c / n, 4), "n": n}


def main():
    tr, dv = load()
    out = {"note": "FPR new-book independent text: exam=红楼梦 whole held out; train=other 5; capacity-matched; NOT full L1/T3; CPU only",
           "pre_registration": "L1-6.8M-FPR-新书独立文本预注册-v1-20261222.md", "steps": STEPS, "batch": BATCH,
           "train_cards": len(tr), "dev_cards": len(dv), "sources": "红楼梦 exam; other 5 train; no overlap", "runs": []}
    for s in SEEDS:
        r = one(s, tr, dv); out["runs"].append(r); print(r, flush=True)
    def mean(k): return round(sum(x[k] for x in out["runs"]) / len(out["runs"]), 4)
    out["means"] = {k: mean(k) for k in ("candidate_acc", "matched_baseline_acc", "field_empty_acc")}
    am, bm, cm = out["means"]["candidate_acc"], out["means"]["matched_baseline_acc"], out["means"]["field_empty_acc"]
    crit = {"A_mean_ge_.75": am >= .75, "B_matched_mean_le_.30": bm <= .30, "C_mean_le_.30": cm <= .30,
            "A_minus_B_matched_ge_.40": (am - bm) >= .40, "A_minus_C_ge_.40": (am - cm) >= .40}
    out["criteria"] = crit; out["passed_prereg"] = bool(all(crit.values())); out["formal_l1_pass_claimed"] = False; out["t3_locked"] = True
    open(os.path.join(HERE, "l1_fpr_newbooks_matched_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["means"], "CRITERIA", crit, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()
