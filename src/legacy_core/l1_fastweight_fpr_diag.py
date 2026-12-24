# -*- coding: utf-8 -*-
"""l1_fastweight_fpr_diag.py: small mechanism diagnostic for Hebbian fast-weight
associative recall on the multi-card FPR task (3x64=192 field). NOT L1 full.
Fast weight W = sum_j value(field_j) outer key(j); read = W @ query(p); head.
CPU only.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
V = 261; N = 192; D = 300


class FastWeightFPR(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.pos = nn.Embedding(N, D)
        self.head = nn.Linear(D, V)

    def forward(self, p, field):
        # p: [B] positions; field: [B,N] token ids
        B = field.size(0)
        vals = self.embed(field)  # [B,N,D]
        keys = self.pos(torch.arange(N, device=field.device)).unsqueeze(0)  # [1,N,D]
        q = self.pos(p)  # [B,D]
        # W = sum_j vals_j outer keys_j / N; read = W @ q
        W = torch.einsum('bnd,bne->bde', vals, keys.expand(B, -1, -1)) / N
        read = torch.einsum('bde,be->bd', W, q)
        return self.head(read)


def batch(cards, g):
    fs, xs, ys = [], [], []
    for _ in range(16):
        idx = [int(torch.randint(0, len(cards), (1,), generator=g).item()) for _ in range(3)]
        field = []
        for i in idx: field += list(cards[i])
        p = int(torch.randint(0, N, (1,), generator=g).item())
        fs.append(field); xs.append(p); ys.append(int(field[p]))
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    d = json.load(open(os.path.join(HERE, "l1_newbooks_cards.json"), encoding="utf-8"))
    tr = [c["tokens"][:64] for c in d["train"]]; dv = [c["tokens"][:64] for c in d["dev"]]
    m = FastWeightFPR(); opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    t0 = time.time(); steps = 300
    for step in range(steps):
        x, f, y = batch(tr, g)
        lg = m(x, f); loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); opt.step()
    xs, fs, ys = [], [], []
    for k in range(240):
        idx = [int(torch.randint(0, len(dv), (1,), generator=g).item()) for _ in range(3)]
        field = []
        for i in idx: field += list(dv[i])
        p = int(torch.randint(0, N, (1,), generator=g).item())
        xs.append(p); fs.append(field); ys.append(int(field[p]))
    x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    m.eval()
    with torch.no_grad():
        acc = float((m(x, f).argmax(-1) == y).float().mean())
        # control: zero field (empty)
        acc_empty = float((m(x, torch.zeros_like(f)).argmax(-1) == y).float().mean())
    out = {"note": "small Hebbian fast-weight FPR diagnostic; NOT L1; params small", "steps": steps,
           "params": sum(p.numel() for p in m.parameters()), "elapsed_s": round(time.time() - t0, 1),
           "candidate_acc": round(acc, 4), "field_empty_acc": round(acc_empty, 4), "n": 240}
    open(os.path.join(HERE, "l1_fastweight_fpr_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
