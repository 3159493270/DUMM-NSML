# -*- coding: utf-8 -*-
"""l1_rule_cond_k8_nex15_fieldself_diag.py: field self-attention (low-rank, r=16)
before static field reader, on non-oracle conditional k8 rule with 15 examples.
CPU only; diagnostic, NOT L1 full.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_rule_cond_k8_nex15_diag import gen_task

HERE = os.path.dirname(os.path.abspath(__file__))


class FieldSelfAttnL1(L1FieldCandidate):
    def __init__(self, r=16):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.fq = nn.Parameter(torch.randn(r, 300) * 0.02)
        self.fk = nn.Parameter(torch.randn(r, 300) * 0.02)
        self.fv = nn.Parameter(torch.randn(r, 300) * 0.02)
        self.fo = nn.Parameter(torch.randn(300, r) * 0.02)

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        last = h[:, -1, :]
        if field_ids is not None and field_ids.numel() > 0:
            if field_ids.dim() == 1:
                fe = self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
            else:
                fe = self.embed(field_ids)
            fe = fe + self.pos(torch.arange(fe.size(1), device=fe.device))[None, :, :]
            q = fe @ self.fq.t(); k = fe @ self.fk.t(); v = fe @ self.fv.t()
            att = torch.softmax(q @ k.transpose(1, 2) / (self.fq.size(0) ** 0.5), dim=-1)
            ctx = att @ v
            fe = fe + ctx @ self.fo.t()
            if self.field_reader is not None:
                last = last + self.field_reader(last, fe)
        h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        return self.head(self.ln(h))


def batch(g, n=16):
    xs, fs, ys = [], [], []
    for _ in range(n):
        x, y = gen_task(g)
        xs.append([x[-1]]); fs.append(list(x[:-1])); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    cand = FieldSelfAttnL1(); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 2000
    for step in range(steps):
        x, f, y = batch(g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    ge = torch.Generator().manual_seed(20261251 + 777)
    xs, fs, ys = [], [], []
    for _ in range(256):
        x, y = gen_task(ge); xs.append([x[-1]]); fs.append(list(x[:-1])); ys.append(y)
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = len(y)
    with torch.no_grad():
        for i in range(0, n, 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
    out = {"note": "field self-attention + static field reader on non-oracle conditional k8 rule, 15 examples; NOT L1 result",
           "steps": steps, "batch": 16, "r": 16,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "candidate_acc": round(ok_a / n, 4),
           "baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_c / n, 4), "n": n,
           "context_reference": 1.0, "fastweight_reference": 0.8359}
    open(os.path.join(HERE, "l1_rule_cond_k8_nex15_fieldself_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
