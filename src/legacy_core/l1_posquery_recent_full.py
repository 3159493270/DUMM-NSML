# -*- coding: utf-8 -*-
"""l1_posquery_recent_full.py: 3-seed full for posquery deep reader, recent64 field,
input=last token, target=next token (NOT in field). CPU only; prereg v1; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_deepreader_longctx_diag import DeepReaderCandidate
from l1_memory_longctx_diag import load, REC

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]
STEPS = 1000; BATCH = 16


def batch(seqs, g):
    xs, fs, ys = [], [], []
    for s in seqs:
        p = int(torch.randint(REC, len(s), (1,), generator=g).item())
        field = list(s[p - REC:p])
        xs.append([field[-1]]); fs.append(field); ys.append(int(s[p]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def one(seed, tr, dv):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    cand = DeepReaderCandidate(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        idx = torch.randint(0, len(tr), (BATCH,), generator=g)
        x, f, y = batch([tr[int(i)] for i in idx], g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False, query_pos_idx=REC - 1)[:, -1, :]
        loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(f, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    xs, fs, ys = [], [], []
    for s in dv:
        for p in range(REC, len(s)):
            field = list(s[p - REC:p])
            xs.append([field[-1]]); fs.append(field); ys.append(int(s[p]))
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=False, query_pos_idx=REC - 1)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(ff, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=False, query_pos_idx=REC - 1)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1),
            "params": {"deep_candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
            "gates_sigmoid": [round(float(torch.sigmoid(g)), 4) for g in cand.gates],
            "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
            "field_empty_acc": round(ok_c / n, 4), "n": n}


def main():
    tr, dv = load(); out = {"note": "posquery deep reader recent64 non-oracle 3 seeds full; NOT full L1/T3; CPU only",
                            "pre_registration": "L1-6.8M-posquery-recent-预注册-v1-20261222.md", "steps": STEPS, "batch": BATCH, "runs": []}
    for s in SEEDS:
        r = one(s, tr, dv); out["runs"].append(r); print(r, flush=True)
    def mean(k): return round(sum(x[k] for x in out["runs"]) / len(out["runs"]), 4)
    out["means"] = {k: mean(k) for k in ("candidate_acc", "baseline_acc", "field_empty_acc")}
    am, bm, cm = out["means"]["candidate_acc"], out["means"]["baseline_acc"], out["means"]["field_empty_acc"]
    crit = {"A_mean_ge_B": am >= bm, "A_minus_C_ge_.05": (am - cm) >= .05, "A_mean_ge_.20": am >= .20}
    out["criteria"] = crit; out["passed_prereg"] = bool(all(crit.values()))
    out["formal_l1_pass_claimed"] = False; out["t3_locked"] = True
    open(os.path.join(HERE, "l1_posquery_recent_full_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEANS", out["means"], "CRITERIA", crit, "PASS", out["passed_prereg"], flush=True)


if __name__ == "__main__":
    main()
