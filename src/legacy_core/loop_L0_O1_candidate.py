# -*- coding: utf-8 -*-
"""Loop L0 / O1 candidate skeleton — operator-① token-level late-interaction reader.

Candidate: LateInteractionSlotReader (MaxSim over UTF-8 byte tokens + byte-bigram
hash units). Unique change vs single-head BigramSlotReader:
    baseline: v = normalize(mean(E[ids]) + mean(G[bigrams])); score = (v_q . v_k) * scale
    candidate: units = concat(E[ids], G[bigrams]); L2-normalize each unit;
               score = scale * mean_{u in query} max_{v in key} (u . v)
Parameters are identical (164,480); same features/tokenization/data/optimizer/
epochs/seeds/scale. No extra heads/layers/parameters, no retrieval fallback.

NOT a Gate. Reads loop_fresh24.json for evaluation and does NOT evaluate the spent
dev sets P17/R15/clean32/fam_clean/qa_probe. Writes only its own results JSON when
run by the main controller. Does not modify shared code/data/checkpoints.
"""
import argparse
import json
import os
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from gate2c_pilot2 import (  # shared definitions; imported read-only
    BigramSlotReader,
    toks,
    bigrams,
    parse_field,
    SEP,
    EOS,
    V,
    D,
    B,
)

MAN = os.path.join(HERE, "gate2c_manifest.json")
FRESH = os.path.join(HERE, "loop_fresh24.json")
OUT = os.path.join(HERE, "loop_L0_O1_candidate_results.json")
SEEDS = [20261221, 20261222, 20261223]
EPOCHS = 400
SCALE = 10.0
LR = 1e-2


class LateInteractionSlotReader(nn.Module):
    """Same embedding tables as BigramSlotReader; only the scoring rule changes.

    Baseline (BigramSlotReader):
        v = F.normalize(mean(E[ids]) + mean(G[bigrams(ids)]), dim=-1)
        score = (v_q @ v_k.T) * scale
    Candidate:
        U = concat(E[ids], G[bigrams(ids)]) with every unit L2-normalized
        score(q, k) = scale * mean_{u in U_q} max_{v in U_k} (u . v)
    """

    def __init__(self, d=D, scale=SCALE):
        super().__init__()
        self.embed = nn.Embedding(V, d)
        self.bigram = nn.Embedding(B, d)
        self.d = d
        self.scale = scale

    def units(self, ids):
        parts = [self.embed(torch.tensor(ids, dtype=torch.long))]
        bg = bigrams(ids)
        if bg:
            parts.append(self.bigram(torch.tensor(bg, dtype=torch.long)))
        u = torch.cat(parts, 0)
        return F.normalize(u, dim=-1)

    def encode_units(self, ids_list):
        us = [self.units(ids) for ids in ids_list]
        lmax = max(u.size(0) for u in us)
        out = us[0].new_zeros((len(us), lmax, self.d))
        mask = torch.zeros((len(us), lmax), dtype=torch.bool, device=us[0].device)
        for i, u in enumerate(us):
            out[i, : u.size(0)] = u
            mask[i, : u.size(0)] = True
        return out, mask

    def forward(self, qs, keys):
        uq, mq = self.encode_units(qs)
        uk, mk = self.encode_units(keys)
        scores = []
        for i in range(uq.size(0)):
            sim = torch.einsum("ld,krd->lkr", uq[i], uk)
            sim = sim.masked_fill(~mk.unsqueeze(0), -1e4)
            maxsim = sim.max(dim=-1).values  # (Lq, K)
            maxsim = maxsim.masked_fill(~mq[i].unsqueeze(-1), 0.0)
            scores.append(maxsim.sum(dim=0) / mq[i].sum().clamp_min(1))
        return torch.stack(scores) * self.scale


def load_fresh(path):
    """Read loop_fresh24.json with a tolerant schema:
    top-level list, or dict with questions/items/fresh24/fresh/data.
    Item fields: prompt|q|question, answer|a|gold, must_contain|must (default [answer]), id.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Wait for H1 to freeze loop_fresh24.json; "
            "this skeleton never falls back to spent sets."
        )
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = None
        for key in ("questions", "items", "fresh24", "fresh", "data"):
            if isinstance(raw.get(key), list):
                items = raw[key]
                break
        if items is None:
            raise ValueError(
                "loop_fresh24.json must be a list or a dict containing "
                "one of: questions / items / fresh24 / fresh / data"
            )
    else:
        raise ValueError("unsupported loop_fresh24.json top-level type")

    out = []
    for i, it in enumerate(items):
        q = it.get("prompt") or it.get("q") or it.get("question")
        a = it.get("answer")
        if a is None:
            a = it.get("a")
        if a is None:
            a = it.get("gold")
        if not q or a is None:
            raise ValueError(f"fresh item {i} missing prompt/answer")
        must = it.get("must_contain")
        if must is None:
            must = it.get("must")
        if must is None:
            must = [a]
        if isinstance(must, str):
            must = [must]
        must = [m for m in must if m]
        if not must:
            must = [a]
        out.append(
            {
                "id": it.get("id") or f"fresh-{i + 1:02d}",
                "prompt": q,
                "answer": a,
                "must_contain": must,
            }
        )
    if len(out) != 24:
        print(f"WARN: fresh file has {len(out)} items, expected 24", file=sys.stderr)
    return out


def _norm_text(s):
    return re.sub(r"\s+", "", s).lower()


def _char_bigrams(s):
    s = _norm_text(s)
    return {s[i : i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}


def _jaccard(a, b):
    A, B_ = _char_bigrams(a), _char_bigrams(b)
    return len(A & B_) / len(A | B_) if (A | B_) else 0.0


def retrieval_eval(man, items):
    kb = man["kb"]
    rows = []
    for it in items:
        best = max(
            range(len(kb)),
            key=lambda i: (_jaccard(it["prompt"], kb[i]["q"]), -i),
        )
        ans = kb[best]["a"]
        rows.append(
            {
                "id": it["id"],
                "q": it["prompt"],
                "gold": it["answer"],
                "pred_slot": kb[best]["id"],
                "pred": ans,
                "must_contain": all(m in ans for m in it["must_contain"]),
                "exact": ans.strip() == it["answer"].strip(),
            }
        )
    n = len(rows)
    return {
        "n": n,
        "must_contain": round(sum(r["must_contain"] for r in rows) / n, 4),
        "exact": round(sum(r["exact"] for r in rows) / n, 4),
        "items": rows,
    }


def train_reader(model_cls, seed, qs, keys, y, epochs):
    torch.manual_seed(seed)
    model = model_cls()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    t0 = time.time()
    losses = []
    for _ in range(epochs):
        scores = model(qs, keys)
        loss = F.cross_entropy(scores, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        train_slot_acc = float((model(qs, keys).argmax(-1) == y).float().mean())
    return model, {
        "elapsed_s": round(time.time() - t0, 2),
        "loss_last20_mean": round(sum(losses[-20:]) / min(20, len(losses)), 4),
        "train_slot_acc": round(train_slot_acc, 4),
    }


def eval_reader(model, items, keys, answers):
    qs = [toks(it["prompt"]) for it in items]
    with torch.no_grad():
        logits = model(qs, keys)
        probs = logits.softmax(-1)
        top2 = logits.topk(2, dim=-1)
        margins = (top2.values[:, 0] - top2.values[:, 1]).tolist()
        maxp = probs.max(-1).values.tolist()
        pred = logits.argmax(-1).tolist()
    rows = []
    for it, p, mg, mp in zip(items, pred, margins, maxp):
        ans = bytes(answers[p]).decode("utf-8", errors="replace")
        rows.append(
            {
                "id": it["id"],
                "q": it["prompt"],
                "gold": it["answer"],
                "pred": ans,
                "pred_slot_idx": p,
                "must_contain": all(m in ans for m in it["must_contain"]),
                "exact": ans.strip() == it["answer"].strip(),
                "margin": round(mg, 4),
                "max_prob": round(mp, 4),
            }
        )
    n = len(rows)
    return {
        "n": n,
        "must_contain": round(sum(r["must_contain"] for r in rows) / n, 4),
        "exact": round(sum(r["exact"] for r in rows) / n, 4),
        "items": rows,
    }


def summarize(runs):
    vals = [r["eval"]["must_contain"] for r in runs]
    ex = [r["eval"]["exact"] for r in runs]
    mean = sum(vals) / len(vals)
    std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
    return {
        "must_mean": round(mean, 4),
        "must_std": round(std, 4),
        "exact_mean": round(sum(ex) / len(ex), 4),
        "train_slot_acc_min": min(r["train"]["train_slot_acc"] for r in runs),
    }


def main():
    ap = argparse.ArgumentParser(description="Loop L0 O1 candidate skeleton (fresh24 only; not a gate)")
    ap.add_argument("--fresh", default=FRESH)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--no-baselines", action="store_true")
    args = ap.parse_args()

    try:
        fresh = load_fresh(args.fresh)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

    man = json.load(open(MAN, encoding="utf-8"))
    keys = []
    answers = []
    field = []
    for x in man["kb"]:
        k = toks(x["q"])
        a = toks(x["a"])
        keys.append(k)
        answers.append(a)
        field += k + [SEP] + a + [EOS]
    parsed = parse_field(field)
    assert len(parsed) == 42 and len(field) == 2185, "frozen KB field mismatch"
    sid = {x["id"]: i for i, x in enumerate(man["kb"])}
    train = man["train_queries"]
    qs = [toks(x["prompt"]) for x in train]
    y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)

    # Hygiene diagnostics: only train_queries + kb are touched (no spent splits).
    train_prompts = {_norm_text(x["prompt"]) for x in train}
    kb_qs = {_norm_text(x["q"]) for x in man["kb"]}
    overlap_train = [it["id"] for it in fresh if _norm_text(it["prompt"]) in train_prompts]
    overlap_kb = [it["id"] for it in fresh if _norm_text(it["prompt"]) in kb_qs]

    p_late = sum(p.numel() for p in LateInteractionSlotReader().parameters())
    p_single = sum(p.numel() for p in BigramSlotReader().parameters())
    res = {
        "note": "Loop L0 O1 candidate skeleton: token-level late-interaction slot reader; fresh24 only; NOT a Gate; spent sets (P17/R15/clean32/qa_probe) untouched",
        "candidate": "late_interaction_slot_reader",
        "unique_change_vs_single_head": "scoring rule only: pooled-vector dot product -> unit-level mean-max (MaxSim) late interaction; same embedding tables/features/tokenization/params/optimizer/epochs/seeds/scale",
        "fresh": args.fresh,
        "epochs": args.epochs,
        "seeds": SEEDS,
        "params": {"late_interaction": p_late, "single_head": p_single, "equal": p_late == p_single},
        "hygiene": {
            "exact_prompt_overlap_with_train": overlap_train,
            "exact_prompt_overlap_with_kb_key": overlap_kb,
        },
        "retrieval": retrieval_eval(man, fresh),
    }

    model_specs = [("late_interaction", LateInteractionSlotReader)]
    if not args.no_baselines:
        model_specs.append(("single_head", BigramSlotReader))

    for name, cls in model_specs:
        runs = []
        for seed in SEEDS:
            model, tr = train_reader(cls, seed, qs, keys, y, args.epochs)
            ev = eval_reader(model, fresh, keys, answers)
            runs.append({"seed": seed, "train": tr, "eval": ev})
            print(
                name,
                seed,
                {k: ev[k] for k in ("must_contain", "exact")},
                tr,
                flush=True,
            )
        res[name] = {"summary": summarize(runs), "runs": runs}

    # Pre-registered decision rule (see loop_L0_O1_registration.md).
    n = len(fresh)
    one_item = 1.0 / n
    late = res["late_interaction"]["summary"]
    single = res.get("single_head", {}).get("summary")
    p1 = single is not None and (late["must_mean"] - single["must_mean"]) >= one_item - 1e-9
    p2 = (late["must_mean"] - res["retrieval"]["must_contain"]) >= one_item - 1e-9
    p3 = late["train_slot_acc_min"] >= 0.95
    p4 = late["must_std"] <= 2.0 * one_item + 1e-9
    hygiene_clean = not (overlap_train or overlap_kb)
    checks = {
        "beats_single_head_by_1_item": bool(p1),
        "beats_retrieval_by_1_item": bool(p2),
        "train_fit_all_seeds_ge_0.95": bool(p3),
        "seed_std_le_2_items": bool(p4),
        "hygiene_clean": bool(hygiene_clean),
    }
    res["pre_registered_checks"] = checks
    res["verdict"] = "pass_candidate_criteria" if all(checks.values()) else "fail_candidate_criteria"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("SUMMARY", res["verdict"], late, "retrieval", res["retrieval"]["must_contain"], flush=True)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
