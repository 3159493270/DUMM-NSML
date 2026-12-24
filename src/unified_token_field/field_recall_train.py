# -*- coding: utf-8 -*-
"""Pre-registered atom paired-recall training on ONE flat unified field.
Seeds/800 steps/200 eval epochs fixed in field_recall_preregistration.md.
No page table, no captions, no teacher; synthetic atom tokens only; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES, OFFSET, MODALITY_IDS
from field_model import FieldModel

SEEDS = [20261231, 20261232, 20261233]
OFF = OFFSET["xiangyuan"]
TEXT_MID = MODALITY_IDS["text"]; ATOM_MID = MODALITY_IDS["xiangyuan"]
QUERY = 63  # text byte '?'
KEYS = list(range(8))          # math.symbol.0..7
VALUES = list(range(10, 18))   # math.operator.00..07


def make_batch(rng, n=32, wrong=False):
    xs = []; ms = []; ys = []
    for _ in range(n):
        ks = rng.choice(KEYS, 4, replace=False).tolist()
        vs = rng.integers(10, 18, 4).tolist()
        qi = int(rng.integers(0, 4))
        seq, mods = [], []
        for k, v in zip(ks, vs):
            seq += [OFF + k, OFF + v]; mods += [ATOM_MID, ATOM_MID]
        seq.append(QUERY); mods.append(TEXT_MID)
        if wrong:
            wi = (qi + 1 + int(rng.integers(0, 3))) % 4
            seq.append(OFF + ks[wi]); mods.append(ATOM_MID)
            target = OFF + vs[wi]
        else:
            seq.append(OFF + ks[qi]); mods.append(ATOM_MID)
            target = OFF + vs[qi]
        xs.append(seq); ms.append(mods); ys.append(target)
    return torch.tensor(xs), torch.tensor(ms), torch.tensor(ys)


def evaluate(model, rng, n=200, wrong=False):
    model.eval(); correct = 0; total = 0
    with torch.no_grad():
        for _ in range(n):
            x, m, y = make_batch(rng, 1, wrong=wrong)
            logits = model(x, m)[:, -1]
            correct += int((logits.argmax(-1) == y).sum()); total += 1
    return correct / total


def main():
    torch.set_num_threads(4)
    eval_rng = np.random.default_rng(20261230)  # common fixed eval set per seed
    results = {"prereg": "field_recall_preregistration.md", "seeds": SEEDS,
               "steps": 800, "batch": 32, "eval_n": 200, "random_baseline": 0.125,
               "criterion": "mean normal >= .50 and every seed >= .30", "runs": []}
    t0 = time.time()
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
        opt = torch.optim.Adam(model.parameters(), lr=0.002)
        losses = []
        for step in range(800):
            x, m, y = make_batch(rng, 32)
            logits = model(x, m)[:, -1]
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); losses.append(float(loss.item()))
        model.eval()
        normal = evaluate(model, eval_rng, 200, wrong=False)
        wrong = evaluate(model, eval_rng, 200, wrong=True)
        row = {"seed": seed, "normal_acc": round(normal, 4), "wrong_cue_acc": round(wrong, 4),
               "train_loss_first": round(losses[0], 4), "train_loss_last": round(losses[-1], 4),
               "train_loss_last50": round(float(np.mean(losses[-50:])), 4)}
        results["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "field_recall_seed%d.pt" % seed))
        print("SEED", seed, row, flush=True)
    normal = [r["normal_acc"] for r in results["runs"]]
    wrong = [r["wrong_cue_acc"] for r in results["runs"]]
    results["mean_normal"] = round(float(np.mean(normal)), 4)
    results["mean_wrong_cue"] = round(float(np.mean(wrong)), 4)
    results["passed"] = bool(np.mean(normal) >= .50 and min(normal) >= .30)
    results["elapsed_s"] = round(time.time() - t0, 1)
    results["note"] = ("Synthetic atom paired-recall in ONE flat field; 3 seeds; no page table; no caption; "
                       "no teacher; not full v5/T2/T3/T4/T5; no capability claim beyond this task; no release.")
    open(os.path.join(HERE, "field_recall_results.json"), "w", encoding="utf-8").write(json.dumps(results, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in results.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
