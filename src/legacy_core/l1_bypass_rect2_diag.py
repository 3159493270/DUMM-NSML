# -*- coding: utf-8 -*-
"""l1_bypass_rect2_diag.py: second bypass+rectifier diagnostic — sign-consistent gating,
field-only rectification, and normalize-then-rectify variants.
CPU only; diagnostic, NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_field_probe import L1FieldCandidate
from l1_memory_longctx_diag import load, REC

HERE = os.path.dirname(os.path.abspath(__file__))


class BypassRect2(L1FieldCandidate):
    def __init__(self, mode):
        super().__init__(vocab=261, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.mode = mode
        self.ln_task = torch.nn.LayerNorm(300)
        self.ln_field = torch.nn.LayerNorm(300)

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        h_task = h[:, -1, :]
        if self.field_reader is not None and field_ids is not None and field_ids.numel() > 0:
            if field_ids.dim() == 1:
                fe = self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
            else:
                fe = self.embed(field_ids)
            N = fe.size(1)
            fe = fe + self.pos(torch.arange(N, device=fe.device))[None, :, :]
            q = h_task + (self.pos(torch.tensor([query_pos_idx], device=x.device)) if query_pos_idx is not None else 0)
            h_field = self.field_reader(q, fe)
        else:
            h_field = torch.zeros_like(h_task)
        if self.mode == "signgate":
            h = h_task + h_field * ((h_task * h_field) > 0).float()
        elif self.mode == "field_abs":
            h = h_task + torch.abs(h_field)
        elif self.mode == "norm_abs":
            h = torch.abs(self.ln_task(h_task) + self.ln_field(h_field))
        elif self.mode == "norm_signgate":
            ht = self.ln_task(h_task); hf = self.ln_field(h_field)
            h = ht + hf * ((ht * hf) > 0).float()
        else:
            h = h_task + h_field
        return self.head(self.ln(h))


def batch(seqs, g):
    xs, fs, ys = [], [], []
    for s in seqs:
        p = int(torch.randint(REC, len(s), (1,), generator=g).item())
        field = list(s[p - REC:p])
        xs.append([field[-1]]); fs.append(field); ys.append(int(s[p]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def run(mode, tr, dv):
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    cand = BypassRect2(mode); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        idx = torch.randint(0, len(tr), (16,), generator=g)
        x, f, y = batch([tr[int(i)] for i in idx], g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False, query_pos_idx=REC - 1); loss = F.cross_entropy(lg, y)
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
            ok_a += int((cand(xx, ff, use_pos_query=False, query_pos_idx=REC - 1).argmax(-1) == yy).sum())
            ok_b += int((base(ff, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None, use_pos_query=False, query_pos_idx=REC - 1).argmax(-1) == yy).sum()); n += len(yy)
    return {"mode": mode, "steps": steps, "batch": 16,
            "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
            "elapsed_s": round(time.time() - t0, 1),
            "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
            "field_empty_acc": round(ok_c / n, 4), "n": n}


def main():
    tr, dv = load(); out = {"note": "bypass+rectifier2 diagnostic; NOT L1 result", "runs": []}
    for mode in ("signgate", "field_abs", "norm_abs", "norm_signgate"):
        r = run(mode, tr, dv); out["runs"].append(r); print(r, flush=True)
    open(os.path.join(HERE, "l1_bypass_rect2_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
