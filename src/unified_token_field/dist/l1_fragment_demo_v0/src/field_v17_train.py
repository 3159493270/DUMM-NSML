# -*- coding: utf-8 -*-
"""Pre-registered v17: math-atom addition mod 10 with position+modality
embeddings and a 2-layer causal transformer backbone; 80/20 random holdout."""
import json, math, os, sys, time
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


class FieldAttentionModel(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES),
                 d=128, n_layers=2, n_heads=4, ff=256, max_len=64):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.mod = nn.Embedding(num_modalities, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=ff,
                                           dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, token_ids, modality_ids):
        B, L = token_ids.shape
        h = self.tok(token_ids) + self.mod(modality_ids) + self.pos(torch.arange(L, device=token_ids.device)).unsqueeze(0)
        mask = torch.triu(torch.full((L, L), float("-inf"), device=token_ids.device), diagonal=1)
        h = self.encoder(h, mask=mask)
        return self.head(self.norm(h))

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
    y = torch.tensor([XY + ((a + b) % 10) for a, b in ps])
    model.eval()
    with torch.no_grad():
        logits = model(x, m)[:, -1]
        return round(float((logits.argmax(-1) == y).float().mean()), 4)


def main():
    torch.set_num_threads(4); t0 = time.time()
    train_pairs, hold_pairs = pairs()
    res = {"prereg": "field_v17_preregistration.md", "seeds": SEEDS,
           "train_pairs": len(train_pairs), "holdout_pairs": len(hold_pairs),
           "split": "fixed random seed 20262400", "random_baseline": 0.1,
           "steps": 3000, "batch": 32, "backbone": "FieldAttentionModel d128 L2 H4 causal",
           "criterion": "holdout acc mean >= .80 and every seed >= .70; no NaN",
           "v16_2_preserved": "field_v16_2_results.json", "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = FieldAttentionModel()
        opt = torch.optim.Adam(model.parameters(), lr=0.002); losses = []; nan = False
        for step in range(3000):
            idx = rng.integers(0, len(train_pairs), 32).tolist()
            ps = [train_pairs[i] for i in idx]
            x = torch.tensor([[XY + a, XY + PLUS, XY + b, XY + EQ] for a, b in ps])
            m = torch.tensor([[XY_MID] * 4 for _ in ps])
            y = torch.tensor([XY + ((a + b) % 10) for a, b in ps])
            logits = model(x, m)[:, -1]
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss): nan = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.item()))
        row = {"seed": seed, "nan": nan, "params": model.param_count(),
               "train_acc": evaluate(model, train_pairs), "holdout_acc": evaluate(model, hold_pairs),
               "train_loss_first": round(losses[0], 4) if losses else None,
               "train_loss_last": round(losses[-1], 4) if losses else None}
        res["runs"].append(row); torch.save(model.state_dict(), os.path.join(HERE, "field_v17_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    res["mean_holdout"] = round(float(np.mean([r["holdout_acc"] for r in res["runs"]])), 4)
    res["mean_train"] = round(float(np.mean([r["train_acc"] for r in res["runs"]])), 4)
    finite = all(not r["nan"] for r in res["runs"])
    res["passed"] = bool(res["mean_holdout"] >= .80 and min(r["holdout_acc"] for r in res["runs"]) >= .70 and finite)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v17 math-atom addition mod 10; causal transformer backbone; 80/20 random holdout; "
                   "toy arithmetic only; not full math/T2-T5/capability; no release.")
    open(os.path.join(HERE, "field_v17_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
