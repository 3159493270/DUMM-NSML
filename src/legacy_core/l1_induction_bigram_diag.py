# -*- coding: utf-8 -*-
"""l1_induction_bigram_diag.py: bigram-query token induction — 3 cards (192 field);
query=(q1,q2) bigram unique in field; target=token after it; trigram fast weight
W=sum embed(next) outer (embed(prev2)+embed(prev1)); input=[q1,q2].
CPU only; diagnostic, NOT L1 full.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_induction_multicard_diag import load_cards

HERE = os.path.dirname(os.path.abspath(__file__))
LEN = 64; N = 3; FLEN = LEN * N


class FastBigramQueryL1(L1FieldCandidate):
    def __init__(self):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.fast_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        last = h[:, -1, :]
        if field_ids is not None and field_ids.numel() > 0 and field_ids.size(1) > 2:
            vals = self.embed(field_ids[:, 2:])
            keys = self.embed(field_ids[:, 1:-1]) + self.embed(field_ids[:, :-2])
            W = torch.einsum('bnd,bne->bde', vals, keys) / (field_ids.size(1) - 2)
            q = self.embed(x[:, 0]) + self.embed(x[:, 1])
            last = last + torch.sigmoid(self.fast_gate) * torch.einsum('bde,be->bd', W, q)
        if self.field_reader is not None and field_ids is not None and field_ids.numel() > 0:
            if field_ids.dim() == 1:
                fe = self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
            else:
                fe = self.embed(field_ids)
            fe = fe + self.pos(torch.arange(fe.size(1), device=fe.device))[None, :, :]
            last = last + self.field_reader(last, fe)
        h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        return self.head(self.ln(h))


def make_items(cards, g, n_items):
    items = []; tries = 0
    while len(items) < n_items and tries < n_items * 30:
        tries += 1
        cs = [cards[int(torch.randint(0, len(cards), (1,), generator=g).item())] for _ in range(N)]
        field = []
        for c in cs: field += list(c)
        # unique bigrams and a following token
        counts = {}
        for j in range(len(field) - 1):
            bg = (field[j], field[j + 1]); counts[bg] = counts.get(bg, 0) + 1
        cand = [j for j in range(len(field) - 2) if counts.get((field[j], field[j + 1]), 0) == 1]
        if not cand: continue
        j = cand[int(torch.randint(0, len(cand), (1,), generator=g).item())]
        items.append((int(field[j]), int(field[j + 1]), field, int(field[j + 2])))
    return items


def batch(items, g):
    idx = [int(torch.randint(0, len(items), (1,), generator=g).item()) for _ in range(16)]
    xs, fs, ys = [], [], []
    for i in idx:
        q1, q2, f, y = items[i]
        xs.append([q1, q2]); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    trc, dvc = load_cards()
    tr = make_items(trc, g, 12000); dv = make_items(dvc, g, 512)
    ev = dv[:256]
    cand = FastBigramQueryL1(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 3000
    for step in range(steps):
        x, f, y = batch(tr, g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    xs, fs, ys = [], [], []
    for q1, q2, f, y in ev:
        xs.append([q1, q2]); fs.append(f); ys.append(y)
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "bigram-query token induction diagnostic; oracle target in field; NOT L1 result", "steps": steps,
           "batch": 16, "train_items": len(tr), "dev_items": len(dv), "eval_items": len(ev),
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "fast_gate_sigmoid": round(float(torch.sigmoid(cand.fast_gate)), 4),
           "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_induction_bigram3000_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
