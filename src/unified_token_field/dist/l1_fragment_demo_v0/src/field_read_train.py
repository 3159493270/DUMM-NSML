# -*- coding: utf-8 -*-
"""Pre-registered v1: explicit key-value attention READ operator on ONE flat field.
Same atom paired-recall task as v0; v0 negative is preserved separately."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS
from field_model import FieldModel

SEEDS = [20261241, 20261242, 20261243]
OFF = OFFSET["xiangyuan"]; TEXT_MID = MODALITY_IDS["text"]; ATOM_MID = MODALITY_IDS["xiangyuan"]
QUERY = 63


class FieldReadModel(nn.Module):
    def __init__(self, d=48, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES)):
        super().__init__()
        self.d = d
        self.encoder = FieldModel(vocab_size=vocab_size, num_modalities=num_modalities, d=d)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, token_ids, modality_ids):
        H = self.encoder.encode(token_ids, modality_ids)  # [B,L,d]
        q = self.q_proj(H[:, -1])                          # query key position
        k = self.k_proj(H[:, 0:8:2])                       # 4 key positions
        v = self.v_proj(H[:, 1:8:2])                       # 4 value positions
        scores = torch.einsum("bd,bkd->bk", q, k) / (self.d ** 0.5)
        attn = F.softmax(scores, dim=-1)                   # [B,4]
        r = torch.einsum("bk,bkd->bd", attn, v)
        return self.head(r), attn


def make_batch(rng, n=32, wrong=False):
    xs, ms, ys = [], [], []
    for _ in range(n):
        ks = rng.choice(list(range(8)), 4, replace=False).tolist()
        vs = rng.integers(10, 18, 4).tolist()
        qi = int(rng.integers(0, 4))
        seq, mods = [], []
        for k, v in zip(ks, vs):
            seq += [OFF + k, OFF + v]; mods += [ATOM_MID, ATOM_MID]
        seq.append(QUERY); mods.append(TEXT_MID)
        if wrong:
            wi = (qi + 1 + int(rng.integers(0, 3))) % 4
            seq.append(OFF + ks[wi]); mods.append(ATOM_MID); target = OFF + vs[wi]
        else:
            seq.append(OFF + ks[qi]); mods.append(ATOM_MID); target = OFF + vs[qi]
        xs.append(seq); ms.append(mods); ys.append(target)
    return torch.tensor(xs), torch.tensor(ms), torch.tensor(ys)


def evaluate(model, rng, n=200, wrong=False):
    model.eval(); correct = 0
    with torch.no_grad():
        for _ in range(n):
            x, m, y = make_batch(rng, 1, wrong=wrong)
            logits, _ = model(x, m)
            correct += int((logits.argmax(-1) == y).sum())
    return correct / n


def main():
    torch.set_num_threads(4)
    eval_rng = np.random.default_rng(20261240)
    res = {"prereg": "field_read_preregistration.md", "seeds": SEEDS, "steps": 800,
           "batch": 32, "eval_n": 200, "random_baseline": 0.125,
           "criterion": "mean normal >= .80 and every seed >= .70",
           "v0_negative_preserved": {"mean_normal": 0.3883, "passed": False, "file": "field_recall_results.json"},
           "runs": []}
    t0 = time.time()
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = FieldReadModel(d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002)
        losses = []
        for step in range(800):
            x, m, y = make_batch(rng, 32)
            logits, _ = model(x, m)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); losses.append(float(loss.item()))
        normal = evaluate(model, eval_rng, 200, wrong=False)
        wrong = evaluate(model, eval_rng, 200, wrong=True)
        row = {"seed": seed, "normal_acc": round(normal, 4), "wrong_cue_acc": round(wrong, 4),
               "train_loss_first": round(losses[0], 4), "train_loss_last": round(losses[-1], 4),
               "params": sum(p.numel() for p in model.parameters())}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_read_seed%d.pt" % seed))
        print("SEED", seed, row, flush=True)
    normal = [r["normal_acc"] for r in res["runs"]]
    res["mean_normal"] = round(float(np.mean(normal)), 4)
    res["mean_wrong_cue"] = round(float(np.mean([r["wrong_cue_acc"] for r in res["runs"]])), 4)
    res["passed"] = bool(np.mean(normal) >= .80 and min(normal) >= .70)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("Paired-recall v1 with explicit key-value attention read over ONE flat field; same task as v0; "
                   "3 seeds; no 8-token page; no captions; no teacher; only this toy task; not full v5/T2/T3/T4/T5; no release.")
    open(os.path.join(HERE, "field_read_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
