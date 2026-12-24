# -*- coding: utf-8 -*-
"""gate2c_pilot3.py: fixed probability ensemble of mean-token reader and
bigram reader; 3 seeds; copy answer from field; NOT a gate."""
import json, os, time
import torch
import torch.nn.functional as F

from gate2c_pilot import SlotCopyReader
from gate2c_pilot2 import BigramSlotReader, toks, parse_field, SEP, EOS

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
BASELINE = os.path.join(HERE, "gate2c_baseline_results.json")
OUT = os.path.join(HERE, "gate2c_pilot3_results.json")
SEEDS = [20261221, 20261222, 20261223]
EPOCHS = 400


def train_mean(seed, qs, keys, y):
    torch.manual_seed(seed)
    m = SlotCopyReader(mode="mean")
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(EPOCHS):
        loss = F.cross_entropy(m(qs, keys), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return m


def train_bigram(seed, qs, keys, y):
    torch.manual_seed(seed)
    m = BigramSlotReader()
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(EPOCHS):
        loss = F.cross_entropy(m(qs, keys), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return m


def evaluate(man, mean, bigram, keys, answers):
    out = {}
    for split in ("P17", "R15", "clean32", "fam_clean"):
        items = man[split]
        qlist = [toks(it.get("prompt") or it.get("q")) for it in items]
        with torch.no_grad():
            sm = mean(qlist, keys).softmax(-1)
            sb = bigram(qlist, keys).softmax(-1)
            p = 0.5 * sm + 0.5 * sb
            pred = p.argmax(-1).tolist()
            pred_mean = sm.argmax(-1).tolist()
            pred_big = sb.argmax(-1).tolist()
        rows = []
        for it, pm, pb, pe in zip(items, pred_mean, pred_big, pred):
            ans = bytes(answers[pe]).decode("utf-8", errors="replace")
            must = it.get("must_contain") or []
            rows.append({"id": it["id"], "pred_answer": ans,
                         "must_contain": all(m in ans for m in must),
                         "exact": ans.strip() == (it.get("answer", it.get("a")) or "").strip(),
                         "mean_ok": all(m in bytes(answers[pm]).decode("utf-8", errors="replace") for m in must),
                         "big_ok": all(m in bytes(answers[pb]).decode("utf-8", errors="replace") for m in must)})
        n = len(rows)
        out[split] = {"n": n,
                      "must_contain": round(sum(r["must_contain"] for r in rows) / n, 4),
                      "exact": round(sum(r["exact"] for r in rows) / n, 4),
                      "mean_only_must": round(sum(r["mean_ok"] for r in rows) / n, 4),
                      "bigram_only_must": round(sum(r["big_ok"] for r in rows) / n, 4),
                      "items": rows}
    return out


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    baseline = json.load(open(BASELINE, encoding="utf-8"))
    keys = []; answers = []; field = []
    for x in man["kb"]:
        k = toks(x["q"]); a = toks(x["a"])
        keys.append(k); answers.append(a); field += k + [SEP] + a + [EOS]
    parsed = parse_field(field)
    assert len(parsed) == 42 and len(field) == 2185
    sid = {x["id"]: i for i, x in enumerate(man["kb"])}
    train = man["train_queries"]
    qs = [toks(x["prompt"]) for x in train]
    y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    res = {"note": "Gate 2c pilot 3 (NOT a gate): fixed prob ensemble of mean-token and bigram-hash slot readers; copy answer from field; no B/C/D",
           "seeds": SEEDS, "runs": [], "baseline_retrieval_clean32": baseline["splits"]["clean32"]["retrieval_must_contain"]}
    for seed in SEEDS:
        t0 = time.time()
        mean = train_mean(seed, qs, keys, y)
        big = train_bigram(seed, qs, keys, y)
        splits = evaluate(man, mean, big, keys, answers)
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 2), "splits": splits})
        print("SEED", seed, {k: {kk: vv for kk, vv in splits[k].items() if kk != "items"} for k in splits}, flush=True)
    res["summary"] = {}
    for split in ("P17", "R15", "clean32", "fam_clean"):
        vals = [r["splits"][split]["must_contain"] for r in res["runs"]]
        ex = [r["splits"][split]["exact"] for r in res["runs"]]
        res["summary"][split] = {"must_mean": round(sum(vals) / 3, 4),
                                 "must_std": round((sum((v - sum(vals) / 3) ** 2 for v in vals) / 3) ** 0.5, 4),
                                 "exact_mean": round(sum(ex) / 3, 4)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("SUMMARY", res["summary"], flush=True)


if __name__ == "__main__":
    main()
