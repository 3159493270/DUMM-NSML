# -*- coding: utf-8 -*-
"""l1_memory_split_diag.py: NON-oracle memory-split next-token diagnostic.
Input = recent 32 tokens; field = older 32 tokens (not target); target = next token.
Compare candidate vs recent-only baseline, full-64 baseline, field-empty.
CPU only; NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
TAG, EOS = 259, 260
CTX = 64; HALF = 32


def load():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [[TAG] + c["tokens"] + [EOS] for c in d["train"]]
    dv = [[TAG] + c["tokens"] + [EOS] for c in d["dev"]]
    return tr, dv


def batch(seqs, g):
    old, rec, ys = [], [], []
    for s in seqs:
        p = int(torch.randint(CTX, len(s), (1,), generator=g).item())
        old.append(list(s[p - CTX:p - HALF])); rec.append(list(s[p - HALF:p])); ys.append(int(s[p]))
    return (torch.tensor(old, dtype=torch.long), torch.tensor(rec, dtype=torch.long),
            torch.tensor([o + r for o, r in zip(old, rec)], dtype=torch.long),
            torch.tensor(ys, dtype=torch.long))


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    b_rec = MatchedBaseline(); b_ctx = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4)
    opt_r = torch.optim.Adam(b_rec.parameters(), lr=5e-4); opt_c = torch.optim.Adam(b_ctx.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        old, rec, ctx, y = batch([tr[int(i)] for i in idx], g)
        cand.train(); b_rec.train(); b_ctx.train()
        lg = cand(rec, old, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lr = b_rec(rec, None)[:, -1, :]; lossr = F.cross_entropy(lr, y)
        opt_r.zero_grad(); lossr.backward(); torch.nn.utils.clip_grad_norm_(b_rec.parameters(), 1.0); opt_r.step()
        lc = b_ctx(ctx, None)[:, -1, :]; lossc = F.cross_entropy(lc, y)
        opt_c.zero_grad(); lossc.backward(); torch.nn.utils.clip_grad_norm_(b_ctx.parameters(), 1.0); opt_c.step()
    old, rec, ctx, ys = [], [], [], []
    for s in dv:
        for p in range(CTX, len(s)):
            old.append(list(s[p - CTX:p - HALF])); rec.append(list(s[p - HALF:p])); ctx.append(list(s[p - CTX:p])); ys.append(int(s[p]))
    old = torch.tensor(old, dtype=torch.long); rec = torch.tensor(rec, dtype=torch.long)
    ctx = torch.tensor(ctx, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); b_rec.eval(); b_ctx.eval(); ok_a = ok_r = ok_c = ok_e = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(rec), 32):
            oo = old[i:i+32]; rr = rec[i:i+32]; cc = ctx[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(rr, oo, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_r += int((b_rec(rr, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((b_ctx(cc, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_e += int((cand(rr, None)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "NON-oracle memory-split next-token diagnostic; target NOT in field; NOT L1 result",
           "train_cards": len(tr), "dev_cards": len(dv), "steps": steps, "batch": 16,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "matched_recent": sum(p.numel() for p in b_rec.parameters()), "matched_ctx64": sum(p.numel() for p in b_ctx.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "candidate_recent32_plus_old32": round(ok_a / n, 4), "baseline_recent32": round(ok_r / n, 4),
           "baseline_ctx64": round(ok_c / n, 4), "candidate_field_empty": round(ok_e / n, 4), "n": n}
    open(os.path.join(HERE, "l1_memory_split_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
