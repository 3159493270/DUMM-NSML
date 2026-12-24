# -*- coding: utf-8 -*-
"""Pre-registered v27: fixed 5-order phase (sin/cos) digit features + MLP for
math-atom addition mod 10; 90/10 random split; toy only; negative kept."""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import OFFSET, MODALITY_IDS

SEEDS = [20262301, 20262302, 20262303]
XY = OFFSET["xiangyuan"]; XY_MID = MODALITY_IDS["xiangyuan"]
PLUS = 10; EQ = 14


class FieldFourierAddMLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 10))

    def feats(self, digits):
        x = digits.float() * (2.0 * math.pi / 10.0)
        out = []
        for k in range(1, 6):
            out += [torch.sin(k * x), torch.cos(k * x)]
        return torch.stack(out, dim=-1)

    def forward(self, token_ids, modality_ids):
        a = (token_ids[:, 0] - XY).clamp(0, 9)
        b = (token_ids[:, 2] - XY).clamp(0, 9)
        return self.net(torch.cat([self.feats(a), self.feats(b)], dim=-1))

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


def pairs():
    allp = [(a, b) for a in range(10) for b in range(10)]
    perm = np.random.default_rng(20262600).permutation(len(allp)).tolist()
    hold = set(perm[:10])
    return [allp[i] for i in perm if i not in hold], [allp[i] for i in perm if i in hold]


def evaluate(model, ps):
    x = torch.tensor([[XY + a, XY + PLUS, XY + b, XY + EQ] for a, b in ps])
    m = torch.tensor([[XY_MID] * 4 for _ in ps])
    y = torch.tensor([(a + b) % 10 for a, b in ps])
    model.eval()
    with torch.no_grad():
        return round(float((model(x, m).argmax(-1) == y).float().mean()), 4)


def main():
    torch.set_num_threads(4); t0 = time.time()
    train_pairs, hold_pairs = pairs()
    res = {"prereg": "field_v27_preregistration.md", "seeds": SEEDS,
           "train_pairs": len(train_pairs), "holdout_pairs": len(hold_pairs),
           "split": "90/10 fixed random seed 20262600", "random_baseline": 0.1,
           "steps": 3000, "batch": 32, "backbone": "FieldFourierAddMLP 5-order phase features",
           "criterion": "holdout acc mean >= .80 and every seed >= .70; no NaN",
           "v26_preserved": "field_v26_results.json", "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = FieldFourierAddMLP()
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(3000):
            idx = rng.integers(0, len(train_pairs), 32).tolist()
            ps = [train_pairs[i] for i in idx]
            x = torch.tensor([[XY + a, XY + PLUS, XY + b, XY + EQ] for a, b in ps])
            m = torch.tensor([[XY_MID] * 4 for _ in ps])
            y = torch.tensor([(a + b) % 10 for a, b in ps])
            loss = F.cross_entropy(model(x, m), y)
            if not torch.isfinite(loss): nan = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.item()))
        row = {"seed": seed, "nan": nan, "params": model.param_count(),
               "train_acc": evaluate(model, train_pairs), "holdout_acc": evaluate(model, hold_pairs),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        res["runs"].append(row); torch.save(model.state_dict(), os.path.join(HERE, "field_v27_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    res["mean_holdout"] = round(float(np.mean([r["holdout_acc"] for r in res["runs"]])), 4)
    res["mean_train"] = round(float(np.mean([r["train_acc"] for r in res["runs"]])), 4)
    finite = all(not r["nan"] for r in res["runs"])
    res["passed"] = bool(res["mean_holdout"] >= .80 and min(r["holdout_acc"] for r in res["runs"]) >= .70 and finite)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v27 fixed phase features + MLP for math-atom addition mod 10; "
                   "toy only; not full math/T2-T5/capability; no release.")
    open(os.path.join(HERE, "field_v27_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
