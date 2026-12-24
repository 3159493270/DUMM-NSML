# -*- coding: utf-8 -*-
"""l1_hybrid_longctx_diag.py: real-text future next-token: context working memory
(recent64) + old32 field with fast weight and static field reader.
Target is the future next token (target position not in field; token value may occur in field).
CPU only; diagnostic, NOT L1 full.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_memory_longctx_diag import load, REC, OLD, CTX

HERE = os.path.dirname(os.path.abspath(__file__))


class HybridLongCtx(L1FieldCandidate):
    def __init__(self):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.fast_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        last = h[:, -1, :]
        if field_ids is not None and field_ids.numel() > 0 and field_ids.size(1) > 1:
            vals = self.embed(field_ids[:, 1:]); keys = self.embed(field_ids[:, :-1])
            W = torch.einsum('bnd,bne->bde', vals, keys) / (field_ids.size(1) - 1)
            q = self.embed(x[:, -1])
            fast = torch.einsum('bde,be->bd', W, q)
            last = last + torch.sigmoid(self.fast_gate) * fast
            if self.field_reader is not None:
                fe = self.embed(field_ids)
                fe = fe + self.pos(torch.arange(fe.size(1), device=fe.device))[None, :, :]
                last = last + self.field_reader(last, fe)
        h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        return self.head(self.ln(h))


def batch(seqs, g):
    old, rec, ys = [], [], []
    for s in seqs:
        p = int(torch.randint(CTX, len(s), (1,), generator=g).item())
        old.append(list(s[p - CTX:p - REC])); rec.append(list(s[p - REC:p])); ys.append(int(s[p]))
    return torch.tensor(old, dtype=torch.long), torch.tensor(rec, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    hyb = HybridLongCtx(); base = MatchedBaseline()
    oh = torch.optim.Adam(hyb.parameters(), lr=5e-4); ob = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 2000
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        old, rec, y = batch([tr[int(i)] for i in idx], g)
        hyb.train(); base.train()
        lh = hyb(rec, old, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lh, y)
        oh.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(hyb.parameters(), 1.0); oh.step()
        lb = base(rec, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        ob.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); ob.step()
    old, rec, ys = [], [], []
    for s in dv:
        for p in range(CTX, len(s)):
            old.append(list(s[p - CTX:p - REC])); rec.append(list(s[p - REC:p])); ys.append(int(s[p]))
    old = torch.tensor(old, dtype=torch.long); rec = torch.tensor(rec, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    hyb.eval(); base.eval(); ok_h = ok_b = ok_e = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(rec), 32):
            oo = old[i:i+32]; rr = rec[i:i+32]; yy = y[i:i+32]
            ok_h += int((hyb(rr, oo, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(rr, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_e += int((hyb(rr, None, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "real-text future next-token: recent64 context + old32 field with fast weight; target position not in field; NOT L1 result",
           "steps": steps, "batch": 16, "params": {"hybrid": sum(p.numel() for p in hyb.parameters()), "context_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "hybrid_acc": round(ok_h / n, 4),
           "context_baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_e / n, 4),
           "n": n, "fast_gate_sigmoid": round(float(torch.sigmoid(hyb.fast_gate)), 4)}
    open(os.path.join(HERE, "l1_hybrid_longctx_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
