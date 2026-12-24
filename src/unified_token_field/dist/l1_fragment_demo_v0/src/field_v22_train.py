# -*- coding: utf-8 -*-
"""Pre-registered v22: true carry one-hot fed to ones head in training;
predicted carry at inference; math-atom addition mod 10; toy only."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS

SEEDS = [20262301, 20262302, 20262303]
XY = OFFSET["xiangyuan"]; XY_MID = MODALITY_IDS["xiangyuan"]
PLUS = 10; EQ = 14


class FieldOperandCarryTrueOnesMLP(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES),
                 d=128, hidden=256, max_len=8):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.mod = nn.Embedding(num_modalities, d)
        self.pos = nn.Embedding(max_len, d)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.carry_head = nn.Linear(hidden, 2)
        self.ones_head = nn.Linear(hidden + 2, 10)

    def forward(self, token_ids, modality_ids, carry_true=None):
        L = token_ids.shape[1]
        h = self.tok(token_ids) + self.mod(modality_ids) + self.pos(torch.arange(L, device=token_ids.device)).unsqueeze(0)
        e = h[:, 0] + h[:, 2]
        z = self.net(e)
        carry_logits = self.carry_head(z)
        if carry_true is not None:
            c = F.one_hot(carry_true, num_classes=2).float()
        else:
            c = F.one_hot(carry_logits.argmax(-1), num_classes=2).float()
        ones = self.ones_head(torch.cat([z, c], dim=-1))
        return ones, carry_logits

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


def pairs():
    allp = [(a, b) for a in range(10) for b in range(10)]
    perm = np.random.default_rng(20262400).permutation(len(allp)).tolist()
    hold = set(perm[:20])
    return [allp[i] for i in perm if i not in hold], [allp[i] for i in perm if i in hold]


def evaluate(model, ps):
    x = torch.tensor([[XY + a, XY + PLUS, XY + b, XY + EQ] for a, b in ps])
    m = torch.tensor([[XY_MID] * 4 for _ in ps])
    yo = torch.tensor([(a + b) % 10 for a, b in ps])
    yc = torch.tensor([(a + b) // 10 for a, b in ps])
    model.eval()
    with torch.no_grad():
        lo, lc = model(x, m)
        po = lo.argmax(-1); pc = lc.argmax(-1)
        return {"ones": round(float((po == yo).float().mean()), 4),
                "carry": round(float((pc == yc).float().mean()), 4),
                "joint": round(float(((po == yo) & (pc == yc)).float().mean()), 4)}


def main():
    torch.set_num_threads(4); t0 = time.time()
    train_pairs, hold_pairs = pairs()
    res = {"prereg": "field_v22_preregistration.md", "seeds": SEEDS,
           "train_pairs": len(train_pairs), "holdout_pairs": len(hold_pairs),
           "split": "fixed random seed 20262400", "random_baseline_joint": 0.05,
           "steps": 3000, "batch": 32, "backbone": "FieldOperandCarryTrueOnesMLP",
           "criterion": "inference joint holdout mean >= .80 and every seed >= .70; no NaN",
           "v21_preserved": "field_v21_results.json", "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = FieldOperandCarryTrueOnesMLP()
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(3000):
            idx = rng.integers(0, len(train_pairs), 32).tolist()
            ps = [train_pairs[i] for i in idx]
            x = torch.tensor([[XY + a, XY + PLUS, XY + b, XY + EQ] for a, b in ps])
            m = torch.tensor([[XY_MID] * 4 for _ in ps])
            yo = torch.tensor([(a + b) % 10 for a, b in ps])
            yc = torch.tensor([(a + b) // 10 for a, b in ps])
            lo, lc = model(x, m, carry_true=yc)
            loss = F.cross_entropy(lo, yo) + F.cross_entropy(lc, yc)
            if not torch.isfinite(loss): nan = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.item()))
        row = {"seed": seed, "nan": nan, "params": model.param_count()}
        row.update({"train": evaluate(model, train_pairs), "holdout": evaluate(model, hold_pairs)})
        row["train_loss_first"] = round(losses[0], 4) if losses else None
        row["train_loss_last"] = round(losses[-1], 4) if losses else None
        res["runs"].append(row); torch.save(model.state_dict(), os.path.join(HERE, "field_v22_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    res["mean_holdout_joint"] = round(float(np.mean([r["holdout"]["joint"] for r in res["runs"]])), 4)
    res["mean_holdout_ones"] = round(float(np.mean([r["holdout"]["ones"] for r in res["runs"]])), 4)
    res["mean_holdout_carry"] = round(float(np.mean([r["holdout"]["carry"] for r in res["runs"]])), 4)
    finite = all(not r["nan"] for r in res["runs"])
    res["passed"] = bool(res["mean_holdout_joint"] >= .80 and
                         min(r["holdout"]["joint"] for r in res["runs"]) >= .70 and finite)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v22 true-carry teacher-forced ones head, predicted carry at inference; math-atom addition mod 10; "
                   "toy only; not full math/T2-T5/capability; no release.")
    open(os.path.join(HERE, "field_v22_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
