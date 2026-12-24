# -*- coding: utf-8 -*-
"""l1_induction_multicard_diag.py: multi-card token induction — 3 cards (64 bytes each)
= 192-token field; query=token unique in field; target=next token after it.
Candidate FastInductionL1 (bigram fast weight + static field reader); baseline sees query only.
CPU only; diagnostic, NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_induction_fastweight_diag import FastInductionL1

HERE = os.path.dirname(os.path.abspath(__file__))
LEN = 64; N = 3; FLEN = LEN * N


def load_cards():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [c["tokens"][:LEN] for c in d["train"]]
    dv = [c["tokens"][:LEN] for c in d["dev"]]
    return tr, dv


def make_items(cards, rng, n_items):
    items = []
    tries = 0
    while len(items) < n_items and tries < n_items * 20:
        tries += 1
        cs = [cards[int(torch.randint(0, len(cards), (1,), generator=rng).item())] for _ in range(N)]
        field = []
        for c in cs: field += list(c)
        # unique query tokens excluding last position
        uniq = [q for q in set(field[:-1]) if field.count(q) == 1]
        if not uniq:
            continue
        q = uniq[int(torch.randint(0, len(uniq), (1,), generator=rng).item())]
        p = field.index(q)
        if p >= len(field) - 1: continue
        items.append((q, field, int(field[p + 1])))
    return items


def batch(items, g):
    idx = [int(torch.randint(0, len(items), (1,), generator=g).item()) for _ in range(16)]
    xs, fs, ys = [], [], []
    for i in idx:
        q, f, y = items[i]
        xs.append([q]); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    trc, dvc = load_cards()
    tr = make_items(trc, g, 12000)
    dv = make_items(dvc, g, 512)
    ev = dv[:256]
    cand = FastInductionL1(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 1000
    for step in range(steps):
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
    out = {"note": "multi-card token induction diagnostic; oracle target in field; NOT L1 result", "steps": steps, "batch": 16,
           "cards": N, "field_len": FLEN, "train_items": len(tr), "dev_items": len(dv), "eval_items": len(ev),
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "fast_gate_sigmoid": round(float(torch.sigmoid(cand.fast_gate)), 4),
           "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_induction_multicard1000_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
