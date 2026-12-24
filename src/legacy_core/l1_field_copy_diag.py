# -*- coding: utf-8 -*-
"""l1_field_copy_diag.py: tiny mechanism diagnostic — can FieldTokenReader copy field[p]
when query is position p? Small model (D64/2L); NOT L1 result; CPU only.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate

HERE = os.path.dirname(os.path.abspath(__file__))
V = 261; L = 16; D = 64; EPOCHS = 300; B = 64; STEPS = 300


def main():
    torch.manual_seed(20261251)
    g = torch.Generator().manual_seed(20261251)
    cand = L1FieldCandidate(vocab=V, d=D, layers=2, heads=4, ff=128, seq=L)
    base = L1FieldCandidate(vocab=V, d=D, layers=2, heads=4, ff=128, seq=L)
    base.field_reader = None
    params = {"candidate": sum(p.numel() for p in cand.parameters()),
              "baseline": sum(p.numel() for p in base.parameters())}
    opt = torch.optim.Adam(cand.parameters(), lr=2e-3)
    opt_b = torch.optim.Adam(base.parameters(), lr=2e-3)
    out = {"note": "tiny copy diagnostic only; NOT L1", "params": params, "task": {"field_len": L, "vocab": V, "batch": B, "steps": STEPS}}
    t0 = time.time()
    for step in range(STEPS):
        field = torch.randint(0, V, (B, L), generator=g)
        pos = torch.randint(0, L, (B,), generator=g)
        x = pos.unsqueeze(1)
        y = field[torch.arange(B), pos]
        cand.train(); base.train()
        lg = cand(x, field, use_pos_query=True)[:, -1, :]
        loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); opt.step()
        lb = base(x, None)[:, -1, :]
        loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); opt_b.step()
    # eval fixed
    field = torch.randint(0, V, (B, L), generator=g)
    pos = torch.randint(0, L, (B,), generator=g)
    x = pos.unsqueeze(1); y = field[torch.arange(B), pos]
    cand.eval(); base.eval()
    with torch.no_grad():
        ac = (cand(x, field, use_pos_query=True)[:, -1, :].argmax(-1) == y).float().mean().item()
        ab = (base(x, None)[:, -1, :].argmax(-1) == y).float().mean().item()
        ac_empty = (cand(x, None)[:, -1, :].argmax(-1) == y).float().mean().item()
    out.update({"elapsed_s": round(time.time() - t0, 2), "candidate_acc": round(ac, 4),
                "baseline_acc": round(ab, 4), "candidate_empty_acc": round(ac_empty, 4),
                "chance": round(1 / L, 4)})
    open(os.path.join(HERE, "l1_field_copy_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
