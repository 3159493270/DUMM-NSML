# -*- coding: utf-8 -*-
"""gate2c_pilot4.py: operator-① exploratory candidate — 4-head bigram slot reader
(mean of head logits; copy answer from field); 3 seeds; NOT a gate."""
import json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from gate2c_pilot2 import toks, parse_field, SEP, EOS, B

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
BASELINE = os.path.join(HERE, "gate2c_baseline_results.json")
PROBE = os.path.join(os.path.dirname(HERE), "教材", "qa_probe.json")
OUT = os.path.join(HERE, "gate2c_pilot4_results.json")
SEEDS = [20261221, 20261222, 20261223]
EPOCHS = 400
D = 128; HEADS = 4; V = 261


def bigrams(ids):
    return [(ids[i] * 257 + ids[i + 1] * 65537 + 13) % B for i in range(len(ids) - 1)]


class MultiHeadBigramReader(nn.Module):
    def __init__(self, d=D, heads=HEADS, scale=10.0):
        super().__init__()
        self.embed = nn.Embedding(V, d)
        self.bigram = nn.Embedding(B, d)
        self.heads = heads
        self.scale = scale
        self.wq = nn.ModuleList([nn.Linear(d, d) for _ in range(heads)])
        self.wk = nn.ModuleList([nn.Linear(d, d) for _ in range(heads)])

    def encode(self, ids_list):
        vs = []
        for ids in ids_list:
            it = torch.tensor(ids, dtype=torch.long)
            v = self.embed(it).mean(0)
            bg = bigrams(ids)
            if bg:
                v = v + self.bigram(torch.tensor(bg, dtype=torch.long)).mean(0)
            vs.append(v)
        return F.normalize(torch.stack(vs), dim=-1)

    def forward(self, qs, keys):
        q = self.encode(qs); k = self.encode(keys)
        logits = 0
        for h in range(self.heads):
            qh = self.wq[h](q); kh = self.wk[h](k)
            logits = logits + (qh @ kh.t()) * self.scale / (D ** 0.5)
        return logits / self.heads


def eval_split(model, items, keys, answers, probe=False):
    qs = [toks(it.get("prompt") or it.get("q")) for it in items]
    with torch.no_grad():
        pred = model(qs, keys).argmax(-1).tolist()
    rows = []
    for it, p in zip(items, pred):
        ans = bytes(answers[p]).decode("utf-8", errors="replace")
        must = it.get("must_contain") or [it.get("a") or it.get("answer")]
        rows.append({"id": it["id"], "pred": ans,
                     "must_contain": all(m in ans for m in must),
                     "exact": ans.strip() == (it.get("answer", it.get("a")) or "").strip()})
    n = len(rows)
    return {"n": n, "must_contain": round(sum(r["must_contain"] for r in rows) / n, 4),
            "exact": round(sum(r["exact"] for r in rows) / n, 4), "items": rows}


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    baseline = json.load(open(BASELINE, encoding="utf-8"))
    probe = json.load(open(PROBE, encoding="utf-8"))["questions"]
    probe_items = [{"id": x["id"], "prompt": x["q"], "answer": x["a"]} for x in probe]
    keys = []; answers = []; field = []
    for x in man["kb"]:
        k = toks(x["q"]); a = toks(x["a"])
        keys.append(k); answers.append(a); field += k + [SEP] + a + [EOS]
    assert len(parse_field(field)) == 42 and len(field) == 2185
    sid = {x["id"]: i for i, x in enumerate(man["kb"])}
    train = man["train_queries"]
    qs = [toks(x["prompt"]) for x in train]
    y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    res = {"note": "Operator-1 pilot 4: 4-head bigram slot reader; dev sets spent; NOT a gate",
           "seeds": SEEDS, "heads": HEADS, "runs": [],
           "baselines": {"clean32_retrieval": baseline["splits"]["clean32"]["retrieval_must_contain"],
                         "probe_retrieval_must": 0.75}}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = MultiHeadBigramReader()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        t0 = time.time()
        for _ in range(EPOCHS):
            loss = F.cross_entropy(model(qs, keys), y)
            opt.zero_grad(); loss.backward(); opt.step()
        run = {"seed": seed, "elapsed_s": round(time.time() - t0, 2), "splits": {}}
        for split in ("P17", "R15", "clean32", "fam_clean"):
            run["splits"][split] = eval_split(model, man[split], keys, answers)
        run["probe"] = eval_split(model, probe_items, keys, answers, probe=True)
        res["runs"].append(run)
        print("SEED", seed, {k: {kk: vv for kk, vv in run["splits"][k].items() if kk != "items"} for k in run["splits"]},
              "probe", {k: run["probe"][k] for k in ("must_contain", "exact")}, flush=True)
    for split in ("P17", "R15", "clean32", "fam_clean"):
        vals = [r["splits"][split]["must_contain"] for r in res["runs"]]
        res.setdefault("summary", {})[split] = {"must_mean": round(sum(vals) / 3, 4),
                                                "must_std": round((sum((v - sum(vals) / 3) ** 2 for v in vals) / 3) ** 0.5, 4)}
    pv = [r["probe"]["must_contain"] for r in res["runs"]]
    res["summary"]["probe"] = {"must_mean": round(sum(pv) / 3, 4),
                               "must_std": round((sum((v - sum(pv) / 3) ** 2 for v in pv) / 3) ** 0.5, 4)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("SUMMARY", res["summary"], flush=True)


if __name__ == "__main__":
    main()
