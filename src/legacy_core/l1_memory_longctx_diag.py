# -*- coding: utf-8 -*-
"""l1_memory_longctx_diag.py: NON-oracle long-context memory test.
Input=recent 64 tokens; field=older 32 tokens (target NOT in field); target=next token.
Baseline=capacity-matched Transformer on the same recent 64 tokens only.
CPU only; NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
TAG, EOS = 259, 260
REC = 64; OLD = 32; CTX = REC + OLD


def load():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [[TAG] + c["tokens"] + [EOS] for c in d["train"]]
    dv = [[TAG] + c["tokens"] + [EOS] for c in d["dev"]]
    return tr, dv


def batch(seqs, g):
    old, rec, ys = [], [], []
    for s in seqs:
        p = int(torch.randint(CTX, len(s), (1,), generator=g).item())
        old.append(list(s[p - CTX:p - REC])); rec.append(list(s[p - REC:p])); ys.append(int(s[p]))
    return torch.tensor(old, dtype=torch.long), torch.tensor(rec, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        old, rec, y = batch([tr[int(i)] for i in idx], g)
        cand.train(); base.train()
        lg = cand(rec, old, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(rec, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    old, rec, ys = [], [], []
    for s in dv:
        for p in range(CTX, len(s)):
            old.append(list(s[p - CTX:p - REC])); rec.append(list(s[p - REC:p])); ys.append(int(s[p]))
    old = torch.tensor(old, dtype=torch.long); rec = torch.tensor(rec, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(rec), 32):
            oo = old[i:i+32]; rr = rec[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(rr, oo, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(rr, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(rr, None)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "NON-oracle long-context memory test; recent64 + old32 field; target NOT in field; NOT L1 result",
           "train_cards": len(tr), "dev_cards": len(dv), "steps": steps, "batch": 16,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "candidate_recent64_old32": round(ok_a / n, 4), "baseline_recent64": round(ok_b / n, 4),
           "candidate_field_empty": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_memory_longctx_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
