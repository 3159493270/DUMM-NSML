# -*- coding: utf-8 -*-
"""l1_gated_longctx_diag.py: operator diagnostic — gated field reader on long-context memory.
Subclass adds a learned gate so the field read can be ignored; otherwise same longctx test.
CPU only; NOT L1 full.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_memory_longctx_diag import load, REC, OLD, CTX

HERE = os.path.dirname(os.path.abspath(__file__))


class GatedCandidate(L1FieldCandidate):
    def __init__(self):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.field_gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x, field_ids=None, use_pos_query=False):
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.encoder(self.embed(x) + self.pos(pos))
        if self.field_reader is not None and field_ids is not None and field_ids.numel() > 0:
            if field_ids.dim() == 1:
                field_emb = self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
            else:
                field_emb = self.embed(field_ids)
            N = field_emb.size(1)
            field_emb = field_emb + self.pos(torch.arange(N, device=field_emb.device))[None, :, :]
            qvec = self.pos(x[:, 0]) if use_pos_query else h[:, -1, :]
            read = self.field_reader(qvec, field_emb)
            gate = torch.sigmoid(self.field_gate)
            last = h[:, -1, :] + gate * read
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
    cand = GatedCandidate(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        old, rec, y = batch([tr[int(i)] for i in idx], g)
        cand.train(); base.train()
        lg = cand(rec, old, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(rec, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    old, rec, ys = [], [], []
    for s in dv:
        for p in range(CTX, len(s)):
            old.append(list(s[p - CTX:p - REC])); rec.append(list(s[p - REC:p])); ys.append(int(s[p]))
    old = torch.tensor(old, dtype=torch.long); rec = torch.tensor(rec, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(rec), 32):
            oo = old[i:i+32]; rr = rec[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(rr, oo, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(rr, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(rr, None)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "gated field-reader diagnostic; NOT L1 result", "steps": steps, "batch": 16,
           "params": {"gated_candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "gate_sigmoid": round(float(torch.sigmoid(cand.field_gate)), 4),
           "candidate_gated_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_gated_longctx_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
