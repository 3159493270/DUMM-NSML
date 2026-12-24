# -*- coding: utf-8 -*-
"""l1_memory_diag.py: NON-oracle memory-augmented next-token diagnostic.
Input=current card prefix (first 64); field=ANOTHER card from the same book (not target);
target=current card token s[64]. Baseline sees prefix only. CPU only; NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline

HERE = os.path.dirname(os.path.abspath(__file__))
TAG, EOS = 259, 260
P = 64


def load():
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [{"book": c["book"], "seq": [TAG] + c["tokens"] + [EOS]} for c in d["train"]]
    dv = [{"book": c["book"], "seq": [TAG] + c["tokens"] + [EOS]} for c in d["dev"]]
    return tr, dv


def by_book(items):
    d = {}
    for it in items:
        d.setdefault(it["book"], []).append(it)
    return d


def make_examples(items, g, n_fields=1):
    groups = by_book(items)
    xs, fs, ys = [], [], []
    for it in items:
        s = it["seq"]; group = groups[it["book"]]
        for _ in range(n_fields):
            choice = group[int(torch.randint(0, len(group), (1,), generator=g).item())]
            if choice is it and len(group) > 1:
                choice = group[(group.index(it) + 1) % len(group)]
            xs.append(list(s[:P])); fs.append(list(choice["seq"])); ys.append(int(s[P]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        x, f, y = make_examples([tr[int(i)] for i in idx], g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    x, f, y = make_examples(dv, g, n_fields=4)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "NON-oracle memory-augmented next-token diagnostic; field=another card same book; target NOT in field; NOT L1 result",
           "train_cards": len(tr), "dev_cards": len(dv), "steps": steps, "batch": 16, "eval_fields_per_card": 4,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "candidate_acc": round(ok_a / n, 4), "matched_baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_memory_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
