# -*- coding: utf-8 -*-
"""l1_deepreader_longctx_diag.py: operator fix — apply the shared FieldTokenReader
at EVERY Transformer layer (gated residual), on the long-context memory task.
CPU only; diagnostic, NOT L1 full.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_field_probe import FieldTokenReader, V
from l1_fpr_text_matched import MatchedBaseline
from l1_field_probe import L1FieldCandidate
from l1_memory_longctx_diag import load, REC, OLD, CTX

HERE = os.path.dirname(os.path.abspath(__file__))


class DeepReaderCandidate(nn.Module):
    def __init__(self):
        super().__init__()
        self.d = 300
        self.embed = nn.Embedding(V, 300)
        self.pos = nn.Embedding(256, 300)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=300, nhead=4, dim_feedforward=1200, dropout=0.0,
                                       batch_first=True, activation="gelu", norm_first=True)
            for _ in range(6)])
        self.ln = nn.LayerNorm(300)
        self.head = nn.Linear(300, V, bias=False)
        self.field_reader = FieldTokenReader(300, 4)
        self.gates = nn.Parameter(torch.zeros(6))

    def field_emb(self, field_ids, B):
        if field_ids.dim() == 1:
            e = self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
        else:
            e = self.embed(field_ids)
        N = e.size(1)
        return e + self.pos(torch.arange(N, device=e.device))[None, :, :]

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0))
        fe = self.field_emb(field_ids, B) if field_ids is not None else None
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if fe is not None:
                qvec = h[:, -1, :]
                if query_pos_idx is not None:
                    qvec = qvec + self.pos(torch.tensor([query_pos_idx], device=x.device))
                read = self.field_reader(qvec, fe)
                last = h[:, -1, :] + torch.sigmoid(self.gates[i]) * read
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
    cand = DeepReaderCandidate(); base = MatchedBaseline()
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
    out = {"note": "deep per-layer field-reader diagnostic; NOT L1 result", "steps": steps, "batch": 16,
           "params": {"deep_candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "gates_sigmoid": [round(float(torch.sigmoid(g)), 4) for g in cand.gates],
           "candidate_deep_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_deepreader_longctx_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
