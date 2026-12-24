# -*- coding: utf-8 -*-
"""l1_future_newbooks_matched.py: future-token field read on independent new books (红楼梦 held out).
3 seeds full; capacity-matched baseline; CPU only; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]; STEPS = 500; BATCH = 16
TAG, EOS = 259, 260


def load():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [[TAG] + c["tokens"] + [EOS] for c in d["train"]]
    dv = [[TAG] + c["tokens"] + [EOS] for c in d["dev"]]
    return tr, dv


def cut_of(seq): return (len(seq) - 1) // 2


def make(seqs):
    xs, fs, ys = [], [], []
    for s in seqs:
        c = cut_of(s); xs.append(list(s[:c])); fs.append(list(s)); ys.append(int(s[c]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def one(seed, tr, dv):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        idx = torch.randint(0, len(tr), (BATCH,), generator=g)
        xs, fs, ys = [], [], []
        for i in idx:
            s = tr[int(i)]; c = cut_of(s); xs.append(list(s[:c])); fs.append(list(s)); ys.append(int(s[c]))
        x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    x, f, y = make(dv); cand.eval(); base.eval()
    with torch.no_grad():
        la = cand(x, f, use_pos_query=False)[:, -1, :]
        lb = base(x, None)[:, -1, :]
        lc = cand(x, None)[:, -1, :]
        ok_a = int((la.argmax(-1) == y).sum()); ok_b = int((lb.argmax(-1) == y).sum()); ok_c = int((lc.argmax(-1) == y).sum())
        n = len(y)
        ce_a = float(F.cross_entropy(la, y)); ce_b = float(F.cross_entropy(lb, y)); ce_c = float(F.cross_entropy(lc, y))
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1),
            "params": {"candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
            "candidate_acc": round(ok_a / n, 4), "matched_baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_c / n, 4),
            "candidate_ce": round(ce_a, 4), "matched_baseline_ce": round(ce_b, 4), "field_empty_ce": round(ce_c, 4), "n": n}


def main():
    tr, dv = load(); out = {"note": "future-token field read on new-book independent text (红楼梦 held out); capacity-matched; NOT full L1/T3; CPU only",
                            "pre_registration": "L1-6.8M-future-token-新书独立文本预注册-v1-20261222.md", "steps": STEPS, "batch": BATCH,
                            "train_cards": len(tr), "dev_cards": len(dv), "runs": []}
    for s in SEEDS:
        r = one(s, tr, dv); out["runs"].append(r); print(r, flush=True)
    def mean(k): return round(sum(x[k] for x in out["runs"]) / len(out["runs"]), 4)
    out["means"] = {k: mean(k) for k in ("candidate_acc", "matched_baseline_acc", "field_empty_acc", "candidate_ce", "matched_baseline_ce", "field_empty_ce")}
    am, bm, cm = out["means"]["candidate_acc"], out["means"]["matched_baseline_acc"], out["means"]["field_empty_acc"]
    crit = {"A_mean_ge_.75": am >= .75, "B_matched_mean_le_.30": bm <= .30, "C_mean_le_.30": cm <= .30,
            "A_minus_B_matched_ge_.40": (am - bm) >= .40, "A_minus_C_ge_.40": (am - cm) >= .40}
    out["criteria"] = crit; out["passed_prereg"] = bool(all(crit.values())); out["formal_l1_pass_claimed"] = False; out["t3_locked"] = True
    open(os.path.join(HERE, "l1_future_newbooks_matched_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["means"], "CRITERIA", crit, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()
