# -*- coding: utf-8 -*-
"""l1_induction_fastweight_diag.py: token-induction diagnostic — field=full card,
query=unique token from card, target=the token after it; candidate has Hebbian bigram
fast weight W=sum embed(next) outer embed(prev) plus static field reader.
NOT L1 full; CPU only.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_memory_longctx_diag import load as load_text

HERE = os.path.dirname(os.path.abspath(__file__))
TAG, EOS = 259, 260


class FastInductionL1(L1FieldCandidate):
    def __init__(self):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.fast_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        last = h[:, -1, :]
        if field_ids is not None and field_ids.numel() > 0 and field_ids.size(1) > 1:
            vals = self.embed(field_ids[:, 1:])
            keys = self.embed(field_ids[:, :-1])
            W = torch.einsum('bnd,bne->bde', vals, keys) / (field_ids.size(1) - 1)
            q = self.embed(x[:, 0])
            fast = torch.einsum('bde,be->bd', W, q)
            last = last + torch.sigmoid(self.fast_gate) * fast
        if self.field_reader is not None and field_ids is not None and field_ids.numel() > 0:
            if field_ids.dim() == 1:
                fe = self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
            else:
                fe = self.embed(field_ids)
            fe = fe + self.pos(torch.arange(fe.size(1), device=fe.device))[None, :, :]
            last = last + self.field_reader(last, fe)
        h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        return self.head(self.ln(h))


def make_items(cards):
    out = []
    for toks in cards:
        seq = [TAG] + list(toks) + [EOS]
        for p in range(1, len(seq) - 1):
            q = seq[p]
            if seq.count(q) == 1:
                out.append((q, seq, int(seq[p + 1])))
    return out


def batch(items, g):
    idx = [int(torch.randint(0, len(items), (1,), generator=g).item()) for _ in range(16)]
    xs, fs, ys = [], [], []
    for i in idx:
        q, f, y = items[i]
        xs.append([q]); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = make_items([c["tokens"] for c in d["train"]])
    dv = make_items([c["tokens"] for c in d["dev"]])
    cand = FastInductionL1(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        x, f, y = batch(tr, g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    # eval: up to 256 unique-query dev items
    ev = dv[:256]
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
    out = {"note": "token-induction fast-weight diagnostic; oracle field (target in field); NOT L1 result",
           "steps": steps, "batch": 16, "train_items": len(tr), "dev_items": len(dv), "eval_items": len(ev),
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "fast_gate_sigmoid": round(float(torch.sigmoid(cand.fast_gate)), 4),
           "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_induction_fastweight_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
