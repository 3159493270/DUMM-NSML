# -*- coding: utf-8 -*-
"""l1_context_diag.py: NON-oracle context next-token diagnostic on new-book text.
Candidate: query token + field=past 64 tokens (FieldTokenReader) -> next token.
Baseline: same Transformer (capacity-matched) sees the same past 64 tokens directly -> next token.
Target is NOT in field (it is the future next token). CPU only; NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
TAG, EOS, QUERY = 259, 260, 260
CTX = 64


def load():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [[TAG] + c["tokens"] + [EOS] for c in d["train"]]
    dv = [[TAG] + c["tokens"] + [EOS] for c in d["dev"]]
    return tr, dv


def batch(seqs, g):
    xs, fs, ys, bs = [], [], [], []
    for s in seqs:
        p = int(torch.randint(CTX, len(s), (1,), generator=g).item())  # positions 64..129; target s[p]
        field = list(s[p - CTX:p])
        xs.append([QUERY]); fs.append(field); ys.append(int(s[p])); bs.append(field)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(bs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        x, f, ctx, y = batch([tr[int(i)] for i in idx], g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]
        loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(ctx, None)[:, -1, :]
        loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    # eval all dev cards, p=64..129
    xs, fs, ctxs, ys = [], [], [], []
    for s in dv:
        for p in range(CTX, len(s)):
            xs.append([QUERY]); fs.append(list(s[p - CTX:p])); ctxs.append(list(s[p - CTX:p])); ys.append(int(s[p]))
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); ctx = torch.tensor(ctxs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xx = x[i:i+32]; ff = f[i:i+32]; cc = ctx[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(cc, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "NON-oracle context next-token diagnostic only; target not in field; NOT L1 result",
           "train_cards": len(tr), "dev_cards": len(dv), "steps": steps, "batch": 16,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "candidate_acc": round(ok_a / n, 4), "matched_baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_context_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
