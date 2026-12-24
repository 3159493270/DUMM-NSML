# -*- coding: utf-8 -*-
"""l1_rule_mod3_nex15_diag.py: condition by x mod 3 (instead of parity):
y=x+k if x%3==0 else x-k, k in 1..8, 15 examples; non-oracle (target not in field).
Compare 3-way conditioned fast weight vs context Transformer. Diagnostic only.
"""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_fpr_text_matched import MatchedBaseline
from l1_rule_induction_diag import V16

HERE = os.path.dirname(os.path.abspath(__file__))
NEX = 12; STEPS = 2000


class FastModL1(L1FieldCandidate):
    def __init__(self, mod=3):
        super().__init__(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
        self.mod = mod
        self.fast_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, field_ids=None, use_pos_query=False, query_pos_idx=None):
        B, L = x.shape
        h = self.encoder(self.embed(x) + self.pos(torch.arange(L, device=x.device).unsqueeze(0)))
        last = h[:, -1, :]
        if field_ids is not None and field_ids.numel() > 0 and field_ids.size(1) >= 2:
            keys = self.embed(field_ids[:, 0::2]); vals = self.embed(field_ids[:, 1::2])
            kt = field_ids[:, 0::2]
            q = x[:, 0]
            fast = torch.zeros_like(last)
            for m in range(self.mod):
                mask = (kt % self.mod == m).float().unsqueeze(-1)
                W = torch.einsum('bnd,bne->bde', vals * mask, keys * mask) / mask.sum(dim=1).clamp(min=1).view(B, 1, 1)
                read = torch.einsum('bde,be->bd', W, self.embed(q))
                fast = torch.where((q % self.mod == m).unsqueeze(-1), read, fast)
            last = last + torch.sigmoid(self.fast_gate) * fast
        if self.field_reader is not None and field_ids is not None and field_ids.numel() > 0:
            fe = self.embed(field_ids) if field_ids.dim() > 1 else self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
            fe = fe + self.pos(torch.arange(fe.size(1), device=fe.device))[None, :, :]
            last = last + self.field_reader(last, fe)
        h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        return self.head(self.ln(h))


def make_task(g):
    # Fixed-point construction (no infinite loop): choose q,k and target, then
    # exclude q, target, and any x whose f(x,k)=target from the example keys.
    k = int(torch.randint(1, 9, (1,), generator=g).item())
    q = int(torch.randint(0, 16, (1,), generator=g).item())
    target = (q + k) % 16 if q % 3 == 0 else (q - k) % 16
    bad = {q, target}
    for x in range(16):
        if ((x + k) % 16 if x % 3 == 0 else (x - k) % 16) == target:
            bad.add(x)
    pool = [x for x in range(16) if x not in bad]
    # NEX=12; pool has at least 12 for V16 with this rule.
    idx = torch.randperm(len(pool), generator=g)[:NEX].tolist()
    ex = [pool[i] for i in idx]
    field = []
    for x in ex:
        y = (x + k) % 16 if x % 3 == 0 else (x - k) % 16
        field += [int(x), int(y)]
    assert target not in field
    return [q], field, target


def batch(g, n=16):
    xs, fs, ys = [], [], []
    for _ in range(n):
        q, f, y = make_task(g); xs.append(q); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    cand = FastModL1(mod=3); base = MatchedBaseline()
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        x, f, y = batch(g)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    ge = torch.Generator().manual_seed(20261251 + 777)
    ev = [make_task(ge) for _ in range(256)]
    x = torch.tensor([e[0] for e in ev], dtype=torch.long); f = torch.tensor([e[1] for e in ev], dtype=torch.long); y = torch.tensor([e[2] for e in ev], dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = len(y)
    with torch.no_grad():
        for i in range(0, n, 32):
            ok_a += int((cand(x[i:i+32], f[i:i+32], use_pos_query=False)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
            ok_b += int((base(x[i:i+32], None)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
            ok_c += int((cand(x[i:i+32], None, use_pos_query=False)[:, -1, :].argmax(-1) == y[i:i+32]).sum())
    out = {"note": "mod3-conditioned fast weight on non-oracle rule, 12 examples (fixed: target not in field); NOT L1 result",
           "steps": STEPS, "batch": 16, "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "fast_gate_sigmoid": round(float(torch.sigmoid(cand.fast_gate)), 4),
           "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4),
           "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, "l1_rule_mod3_nex12_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
