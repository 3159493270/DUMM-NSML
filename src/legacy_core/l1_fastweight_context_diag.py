# -*- coding: utf-8 -*-
"""l1_fastweight_context_diag.py: Hebbian bigram fast-weight memory for non-oracle
next-token prediction. Input=last token; field=recent64 (past); target=next future token.
Fast weight learns field bigrams: W = sum embed(next_j) outer embed(prev_j); read = W @ embed(last).
CPU only; diagnostic, NOT L1 full.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_memory_longctx_diag import load, REC

HERE = os.path.dirname(os.path.abspath(__file__))


class FastBigramL1(L1FieldCandidate):
    def __init__(self):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.fast_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        last = h[:, -1, :]
        if field_ids is not None and field_ids.numel() > 0 and field_ids.size(1) > 1:
            vals = self.embed(field_ids[:, 1:])  # next
            keys = self.embed(field_ids[:, :-1])  # prev
            W = torch.einsum('bnd,bne->bde', vals, keys) / (field_ids.size(1) - 1)
            q = self.embed(field_ids[:, -1])
            fast = torch.einsum('bde,be->bd', W, q)
            last = last + torch.sigmoid(self.fast_gate) * fast
        if self.field_reader is not None and field_ids is not None and field_ids.numel() > 0:
            if field_ids.dim() == 1:
                fe = self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
            else:
                fe = self.embed(field_ids)
            fe = fe + self.pos(torch.arange(fe.size(1), device=fe.device))[None, :, :]
            qvec = self.pos(x[:, 0]) if use_pos_query else last
            last = last + self.field_reader(qvec, fe)
        h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        return self.head(self.ln(h))


def batch(seqs, g):
    xs, fs, ys = [], [], []
    for s in seqs:
        p = int(torch.randint(REC, len(s), (1,), generator=g).item())
        field = list(s[p - REC:p])
        xs.append([field[-1]]); fs.append(field); ys.append(int(s[p]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    cand = FastBigramL1(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        x, f, y = batch([tr[int(i)] for i in idx], g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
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
            ok_a += int((cand(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(ff, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "Hebbian bigram fast-weight context next-token diagnostic; NOT L1 result", "steps": steps, "batch": 16,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "fast_gate_sigmoid": round(float(torch.sigmoid(cand.fast_gate)), 4),
           "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_fastweight_context_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
