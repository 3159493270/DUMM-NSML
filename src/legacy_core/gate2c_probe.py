# -*- coding: utf-8 -*-
"""gate2c_probe.py: fresh diagnostic probe on qa_probe (24 untouched questions).
NOT a gate. Uses must_contain=[gold answer] since probe has no must_contain field.
P17/R15 were touched by pilots, so this probe is reported only as fresh diagnostics."""
import json, os, re, time
import torch
import torch.nn.functional as F
from gate2c_pilot import SlotCopyReader
from gate2c_pilot2 import BigramSlotReader, toks, parse_field, SEP, EOS

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
PROBE = os.path.join(os.path.dirname(HERE), "教材", "qa_probe.json")
OUT = os.path.join(HERE, "gate2c_probe_results.json")
SEEDS = [20261221, 20261222, 20261223]
EPOCHS = 400


def norm(s):
    return re.sub(r"\s+", "", s).lower()


def bigrams(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}


def jac(a, b):
    A, B = bigrams(a), bigrams(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def eval_items(man, model_m, model_b, keys, answers, items):
    qlist = [toks(it["prompt"]) for it in items]
    with torch.no_grad():
        pm = model_m(qlist, keys).softmax(-1)
        pb = model_b(qlist, keys).softmax(-1)
        pe = (0.5 * pm + 0.5 * pb).argmax(-1).tolist()
    rows = []
    for it, p in zip(items, pe):
        ans = bytes(answers[p]).decode("utf-8", errors="replace")
        must = it["must_contain"]
        rows.append({"id": it["id"], "q": it["prompt"], "gold": it["answer"], "pred": ans,
                     "must": all(m in ans for m in must), "exact": ans.strip() == it["answer"].strip()})
    return rows


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    probe = json.load(open(PROBE, encoding="utf-8"))["questions"]
    items = [{"id": x["id"], "prompt": x["q"], "answer": x["a"], "must_contain": [x["a"]]} for x in probe]
    keys = []; answers = []; field = []
    for x in man["kb"]:
        k = toks(x["q"]); a = toks(x["a"])
        keys.append(k); answers.append(a); field += k + [SEP] + a + [EOS]
    assert len(parse_field(field)) == 42 and len(field) == 2185
    sid = {x["id"]: i for i, x in enumerate(man["kb"])}
    train = man["train_queries"]
    qs = [toks(x["prompt"]) for x in train]
    y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    # retrieval baseline on probe
    ret_rows = []
    for it in items:
        best = max(man["kb"], key=lambda k: jac(it["prompt"], k["q"]))
        ret_rows.append({"id": it["id"], "pred": best["a"],
                         "must": all(m in best["a"] for m in it["must_contain"]),
                         "exact": best["a"].strip() == it["answer"].strip()})
    out = {"note": "Fresh diagnostic probe on qa_probe 24; NOT a gate; P17/R15 were used by pilots; must_contain=[gold] derived",
           "retrieval": {"must": round(sum(r["must"] for r in ret_rows) / len(ret_rows), 4),
                         "exact": round(sum(r["exact"] for r in ret_rows) / len(ret_rows), 4), "items": ret_rows},
           "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); mm = SlotCopyReader(mode="mean"); opt = torch.optim.Adam(mm.parameters(), lr=1e-2)
        for _ in range(EPOCHS):
            loss = F.cross_entropy(mm(qs, keys), y); opt.zero_grad(); loss.backward(); opt.step()
        torch.manual_seed(seed); mb = BigramSlotReader(); opt = torch.optim.Adam(mb.parameters(), lr=1e-2)
        for _ in range(EPOCHS):
            loss = F.cross_entropy(mb(qs, keys), y); opt.zero_grad(); loss.backward(); opt.step()
        rows = eval_items(man, mm, mb, keys, answers, items)
        row = {"seed": seed, "must": round(sum(r["must"] for r in rows) / len(rows), 4),
               "exact": round(sum(r["exact"] for r in rows) / len(rows), 4), "items": rows}
        out["runs"].append(row); print("SEED", seed, {k: row[k] for k in ("must", "exact")}, flush=True)
    out["summary"] = {k: round(sum(r[k] for r in out["runs"]) / 3, 4) for k in ("must", "exact")}
    open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("RETRIEVAL", {k: out["retrieval"][k] for k in ("must", "exact")}, "ENSEMBLE", out["summary"], flush=True)


if __name__ == "__main__":
    main()
