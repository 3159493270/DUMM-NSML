# -*- coding: utf-8 -*-
"""gate2c_pilot2_seeds.py: 3-seed robustness check for pilot2 bigram slot reader (NOT a gate)."""
import json, os, time
import torch
import torch.nn.functional as F
from gate2c_pilot2 import BigramSlotReader, toks, parse_field, SEP, EOS

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
BASELINE = os.path.join(HERE, "gate2c_baseline_results.json")
OUT = os.path.join(HERE, "gate2c_pilot2_3seed_results.json")
SEEDS = [20261221, 20261222, 20261223]
EPOCHS = 400


def run(seed, man, keys, answers):
    sid = {x["id"]: i for i, x in enumerate(man["kb"])}
    train = man["train_queries"]
    qs = [toks(x["prompt"]) for x in train]
    y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    torch.manual_seed(seed)
    model = BigramSlotReader()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    t0 = time.time()
    for _ in range(EPOCHS):
        scores = model(qs, keys)
        loss = F.cross_entropy(scores, y)
        opt.zero_grad(); loss.backward(); opt.step()
    out = {"seed": seed, "elapsed_s": round(time.time() - t0, 2), "splits": {}}
    for split in ("P17", "R15", "clean32", "fam_clean"):
        items = man[split]
        qlist = [toks(it.get("prompt") or it.get("q")) for it in items]
        with torch.no_grad():
            pred = model(qlist, keys).argmax(-1).tolist()
        rows = []
        for it, p in zip(items, pred):
            ans = bytes(answers[p]).decode("utf-8", errors="replace")
            must = it.get("must_contain") or []
            rows.append({"id": it["id"], "must_contain": all(m in ans for m in must),
                         "exact": ans.strip() == (it.get("answer", it.get("a")) or "").strip()})
        n = len(rows)
        out["splits"][split] = {"n": n,
                                "must_contain": round(sum(r["must_contain"] for r in rows) / n, 4),
                                "exact": round(sum(r["exact"] for r in rows) / n, 4)}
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
    res = {"note": "Gate 2c pilot 2b 3-seed robustness (NOT a gate); bigram slot reader+copy; no B/C/D",
           "seeds": SEEDS, "runs": [], "baseline_retrieval_clean32": baseline["splits"]["clean32"]["retrieval_must_contain"]}
    for s in SEEDS:
        r = run(s, man, keys, answers)
        res["runs"].append(r)
        print("SEED", s, {k: r["splits"][k] for k in r["splits"]}, flush=True)
    for split in ("P17", "R15", "clean32", "fam_clean"):
        vals = [r["splits"][split]["must_contain"] for r in res["runs"]]
        ex = [r["splits"][split]["exact"] for r in res["runs"]]
        res.setdefault("summary", {})[split] = {"must_mean": round(sum(vals) / 3, 4),
                                                "must_std": round((sum((v - sum(vals) / 3) ** 2 for v in vals) / 3) ** 0.5, 4),
                                                "exact_mean": round(sum(ex) / 3, 4)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("SUMMARY", res["summary"], flush=True)


if __name__ == "__main__":
    main()
