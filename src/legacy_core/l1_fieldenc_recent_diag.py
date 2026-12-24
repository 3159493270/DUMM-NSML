# -*- coding: utf-8 -*-
"""l1_fieldenc_recent_diag.py: operator test — low-rank field self-attention
before the per-layer field reader. recent64 field, input=last token, target=next token.
CPU only; diagnostic; NOT L1 full.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_deepreader_longctx_diag import DeepReaderCandidate
from l1_memory_longctx_diag import load, REC

HERE = os.path.dirname(os.path.abspath(__file__))


class LowRankFieldSA(nn.Module):
    def __init__(self, d=300, r=32):
        super().__init__()
        self.q = nn.Linear(d, r, bias=False)
        self.k = nn.Linear(d, r, bias=False)
        self.v = nn.Linear(d, r, bias=False)
        self.o = nn.Linear(r, d, bias=False)
        self.ln = nn.LayerNorm(d)
        self.scale = r ** 0.5

    def forward(self, x):
        q = self.q(x); k = self.k(x); v = self.v(x)
        att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / self.scale, dim=-1)
        out = self.o(torch.matmul(att, v))
        return self.ln(x + out)


class FieldEncCandidate(DeepReaderCandidate):
    def __init__(self):
        super().__init__()
        self.field_sa = LowRankFieldSA(300, 32)

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0))
        fe = self.field_emb(field_ids, B) if field_ids is not None else None
        if fe is not None:
            fe = self.field_sa(fe)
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
    xs, fs, ys = [], [], []
    for s in seqs:
        p = int(torch.randint(REC, len(s), (1,), generator=g).item())
        field = list(s[p - REC:p])
        xs.append([field[-1]]); fs.append(field); ys.append(int(s[p]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = load()
    cand = FieldEncCandidate(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        x, f, y = batch([tr[int(i)] for i in idx], g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False, query_pos_idx=REC - 1)[:, -1, :]
        loss = F.cross_entropy(lg, y)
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
            ok_a += int((cand(xx, ff, use_pos_query=False, query_pos_idx=REC - 1)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(ff, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=False, query_pos_idx=REC - 1)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "field self-attention (low-rank) + deep reader; recent64 field; non-oracle; NOT L1 result", "steps": steps, "batch": 16,
           "params": {"fieldenc_candidate": sum(p.numel() for p in cand.parameters()), "matched_baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1),
           "gates_sigmoid": [round(float(torch.sigmoid(g)), 4) for g in cand.gates],
           "candidate_acc": round(ok_a / n, 4), "baseline_ctx64_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_fieldenc_recent_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
