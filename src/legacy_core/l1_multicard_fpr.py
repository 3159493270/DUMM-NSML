# -*- coding: utf-8 -*-
"""l1_multicard_fpr.py: diagnostic — multi-card positional field recall (3 memory cards,
64 bytes each, concatenated; query = absolute position; target = field[p]).
Oracle field recall; tests memory capacity, NOT non-oracle semantics; CPU only.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
N = 3; LEN = 64; FLEN = N * LEN


def load():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [c["tokens"][:LEN] for c in d["train"]]
    dv = [c["tokens"][:LEN] for c in d["dev"]]
    return tr, dv


def batch(cards, g):
    fs, xs, ys = [], [], []
    for _ in range(16):
        idx = [int(torch.randint(0, len(cards), (1,), generator=g).item()) for _ in range(N)]
        field = []
        for i in idx: field += list(cards[i])
        p = int(torch.randint(0, FLEN, (1,), generator=g).item())
        fs.append(field); xs.append([p]); ys.append(int(field[p]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 2000
    for step in range(steps):
        x, f, y = batch(tr, g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=True)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    # eval fixed 60 dev-root mixes (3 cards each), 4 positions each
    xs, fs, ys = [], [], []
    for k in range(240):
        idx = [int(torch.randint(0, len(dv), (1,), generator=g).item()) for _ in range(N)]
        field = []
        for i in idx: field += list(dv[i])
        p = int(torch.randint(0, FLEN, (1,), generator=g).item())
        xs.append([p]); fs.append(field); ys.append(int(field[p]))
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=True)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=True)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "multi-card positional recall diagnostic; NOT L1 full; oracle field recall",
           "steps": steps, "batch": 16, "cards": N, "field_len": FLEN,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_multicard_fpr2000_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
