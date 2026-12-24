# -*- coding: utf-8 -*-
"""l1_rectifier_diag.py: quick test of the user's 'bypass + rectifier-style sorting' idea.
Task: recent64 field, input=last token, target=next token (NOT in field).
Candidate: task Transformer + per-layer field read (bypass + field) then rectifier on the final
hidden; modes: none / abs / relu / sign; baseline=capacity-matched Transformer seeing recent64.
CPU only; diagnostic, NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_deepreader_longctx_diag import DeepReaderCandidate
from l1_memory_longctx_diag import load, REC

HERE = os.path.dirname(os.path.abspath(__file__))


class RectCandidate(DeepReaderCandidate):
    def __init__(self, mode):
        super().__init__(); self.mode = mode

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
        h = self.ln(h)
        if self.mode == "abs": h = torch.abs(h)
        elif self.mode == "relu": h = F.relu(h)
        elif self.mode == "sign": h = h * torch.sign(h + 1e-6)
        return self.head(h)


def batch(seqs, g):
    xs, fs, ys = [], [], []
    for s in seqs:
        p = int(torch.randint(REC, len(s), (1,), generator=g).item())
        field = list(s[p - REC:p])
        xs.append([field[-1]]); fs.append(field); ys.append(int(s[p]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def run(mode, tr, dv):
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    cand = RectCandidate(mode); base = MatchedBaseline()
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
    return {"mode": mode, "steps": steps, "batch": 16,
            "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
            "elapsed_s": round(time.time() - t0, 1),
            "gates_sigmoid": [round(float(torch.sigmoid(g)), 4) for g in cand.gates],
            "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
            "field_empty_acc": round(ok_c / n, 4), "n": n}


def main():
    tr, dv = load(); out = {"note": "bypass+rectifier diagnostic (rectifier on final hidden); NOT L1 result", "runs": []}
    for mode in ("none", "abs", "relu", "sign"):
        r = run(mode, tr, dv); out["runs"].append(r); print(r, flush=True)
    open(os.path.join(HERE, "l1_rectifier_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
