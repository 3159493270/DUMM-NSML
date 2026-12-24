# -*- coding: utf-8 -*-
"""Byte-level next-byte training on REAL language feed (dictionary/poetry/prose)
in the unified field. Smoke only; not comprehension/capability; no release."""
import gzip, json, math, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
UF = os.path.join(os.path.dirname(os.path.dirname(HERE)), "unified_token_field_v0")
sys.path.insert(0, UF)
from field import VOCAB_SIZE, MODALITIES, MODALITY_IDS
from field_model import FieldModel

SEEDS = [20261501, 20261502, 20261503]
SEQ = 64
TEXT_MID = MODALITY_IDS["text"]
MAX_LEN = 500


def load_lines():
    lines = []
    # dictionary: first 5000 CC-CEDICT entries (real)
    with gzip.open(os.path.join(HERE, "cedict_entries.jsonl.gz"), "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 5000: break
            e = json.loads(line)
            s = e["simplified"] + " " + " ".join(e.get("definitions", []))
            lines.append(("dict", s[:120]))
    # poetry (real)
    with open(os.path.join(HERE, "poetry_lines.jsonl"), encoding="utf-8") as f:
        for line in f:
            e = json.loads(line); lines.append(("poetry", e["text"]))
    # prose (real)
    with gzip.open(os.path.join(HERE, "prose_lines.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line); lines.append(("prose", e["text"]))
    train = []; hold = []
    cnt = {}
    for src, s in lines:
        cnt[src] = cnt.get(src, 0) + 1
        if cnt[src] % 10 == 1:
            hold.append(s)
        else:
            train.append(s)
    return train, hold, {"dict": 5000, "poetry": sum(1 for x in lines if x[0] == "poetry"),
                         "prose": sum(1 for x in lines if x[0] == "prose")}


def encode_lines(lines):
    xs = np.zeros((len(lines), SEQ), dtype=np.int64)
    ys = np.full((len(lines), SEQ), -100, dtype=np.int64)
    for i, s in enumerate(lines):
        b = list(s.encode("utf-8")[:SEQ])
        if len(b) < 2: continue
        xs[i, :len(b)] = b
        ys[i, :len(b) - 1] = b[1:]
        ys[i, len(b) - 1] = -100
    return torch.tensor(xs), torch.tensor(ys)


def evaluate(model, x, y):
    model.eval(); nll = 0.0; correct = 0; total = 0
    with torch.no_grad():
        for i in range(0, len(x), 64):
            xb = x[i:i + 64]; yb = y[i:i + 64]
            logits = model(xb, torch.zeros_like(xb))
            mask = yb >= 0
            if mask.any():
                nll += float(F.cross_entropy(logits[mask], yb[mask], reduction="sum"))
                correct += int((logits[mask].argmax(-1) == yb[mask]).sum())
                total += int(mask.sum())
    return correct / max(1, total), nll / max(1, total)


def main():
    t0 = time.time(); torch.set_num_threads(4)
    train_lines, hold_lines, counts = load_lines()
    xtr, ytr = encode_lines(train_lines); xte, yte = encode_lines(hold_lines[:MAX_LEN])
    # unigram baseline from train targets
    vals = ytr[ytr >= 0].numpy(); freq = np.bincount(vals, minlength=256)
    top = int(freq.argmax()); probs = (freq + 1) / (freq.sum() + 256)
    te_vals = yte[yte >= 0].numpy()
    base_acc = float((te_vals == top).mean())
    base_nll = float(-np.log(probs[te_vals]).mean())
    res = {"prereg": "language_feed_ntp_preregistration.md", "seeds": SEEDS,
           "train_lines": len(train_lines), "holdout_lines_total": len(hold_lines),
           "holdout_eval_lines": int(len(hold_lines[:MAX_LEN])), "seq": SEQ,
           "data_counts": counts, "random_baseline": {"unigram_acc": round(base_acc, 5),
                                                       "unigram_nll": round(base_nll, 5), "top_byte": top},
           "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=48)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3); losses = []
        for step in range(800):
            idx = torch.randint(0, len(xtr), (32,))
            xb = xtr[idx]; yb = ytr[idx]
            logits = model(xb, torch.zeros_like(xb))
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.item()))
        acc, nll = evaluate(model, xte, yte)
        row = {"seed": seed, "holdout_acc": round(acc, 5), "holdout_nll": round(nll, 5),
               "train_loss_first": round(losses[0], 5), "train_loss_last": round(losses[-1], 5)}
        res["runs"].append(row); print("SEED", row, flush=True)
    res["mean_acc"] = round(float(np.mean([r["holdout_acc"] for r in res["runs"]])), 5)
    res["mean_nll"] = round(float(np.mean([r["holdout_nll"] for r in res["runs"]])), 5)
    res["passed"] = bool(res["mean_acc"] >= base_acc + .05)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("Real dictionary/poetry/prose byte-level next-byte training in unified field; 3 seeds; "
                   "no caption/teacher; smoke only; not comprehension/T2/T3/T4/T5/capability; no release.")
    open(os.path.join(HERE, "language_feed_ntp_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
