# -*- coding: utf-8 -*-
"""l1_cloze_diag.py: NON-oracle cloze diagnostic with future-suffix field.
Input=prefix s[:64]; field=suffix s[65:129] (target s[64] is NOT in field);
target=s[64]. Baseline sees prefix only. CPU only; NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
TAG, EOS = 259, 260
P = 64; FLEN = 64


def load():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [[TAG] + c["tokens"] + [EOS] for c in d["train"]]
    dv = [[TAG] + c["tokens"] + [EOS] for c in d["dev"]]
    return tr, dv


def ex(seq):
    # sequence len 130; target idx 64; field suffix 65..128 (64 tokens); input prefix 0..63
    return list(seq[:P]), list(seq[P + 1:P + 1 + FLEN]), int(seq[P])


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        xs, fs, ys = zip(*[ex(tr[int(i)]) for i in idx])
        x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    xs, fs, ys = zip(*[ex(s) for s in dv])
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = len(y)
    with torch.no_grad():
        la = cand(x, f, use_pos_query=False)[:, -1, :]; lb = base(x, None)[:, -1, :]; lc = cand(x, None)[:, -1, :]
        ok_a = int((la.argmax(-1) == y).sum()); ok_b = int((lb.argmax(-1) == y).sum()); ok_c = int((lc.argmax(-1) == y).sum())
    out = {"note": "NON-oracle cloze diagnostic: target s[64] not in suffix field; NOT L1 result",
           "train_cards": len(tr), "dev_cards": len(dv), "steps": steps, "batch": 16,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "candidate_acc": round(ok_a / n, 4), "matched_baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_cloze_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
