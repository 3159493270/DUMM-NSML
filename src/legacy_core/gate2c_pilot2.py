# -*- coding: utf-8 -*-
"""gate2c_pilot2.py: exploratory pilot 2 — token mean + byte-bigram hash slot
reader; copy answer from field; 1 seed; NOT a gate."""
import json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "gate2c_manifest.json")
BASELINE = os.path.join(HERE, "gate2c_baseline_results.json")
OUT = os.path.join(HERE, "gate2c_pilot2_results.json")
SEED = 20261221
SEP, EOS, V = 1, 260, 261
D = 128; B = 1024; EPOCHS = 400


def toks(s):
    return list(s.encode("utf-8"))


def parse_field(field):
    slots = []; i = 0
    while i < len(field):
        j = i
        while j < len(field) and field[j] != SEP:
            j += 1
        if j >= len(field): break
        k = field[i:j]; j += 1; l = j
        while l < len(field) and field[l] != EOS:
            l += 1
        slots.append((k, field[j:l])); i = l + 1
    return slots


def bigrams(ids):
    return [(ids[i] * 257 + ids[i + 1] * 65537 + 13) % B for i in range(len(ids) - 1)]


class BigramSlotReader(nn.Module):
    def __init__(self, d=D, scale=10.0):
        super().__init__()
        self.embed = nn.Embedding(V, d)
        self.bigram = nn.Embedding(B, d)
        self.scale = scale

    def encode(self, ids_list):
        vs = []
        for ids in ids_list:
            ids_t = torch.tensor(ids, dtype=torch.long)
            v = self.embed(ids_t).mean(0)
            bg = bigrams(ids)
            if bg:
                v = v + self.bigram(torch.tensor(bg, dtype=torch.long)).mean(0)
            vs.append(v)
        return F.normalize(torch.stack(vs), dim=-1)

    def forward(self, qs, keys):
        return (self.encode(qs) @ self.encode(keys).t()) * self.scale


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    baseline = json.load(open(BASELINE, encoding="utf-8"))
    kb = man["kb"]
    field = []; keys = []; answers = []
    for x in kb:
        k = toks(x["q"]); a = toks(x["a"])
        field += k + [SEP] + a + [EOS]; keys.append(k); answers.append(a)
    parsed = parse_field(field)
    assert len(parsed) == 42 and len(field) == 2185
    assert [p[0] for p in parsed] == keys and [p[1] for p in parsed] == answers
    sid = {x["id"]: i for i, x in enumerate(kb)}
    train = man["train_queries"]
    qs = [toks(x["prompt"]) for x in train]
    y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    torch.manual_seed(SEED)
    model = BigramSlotReader()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    t0 = time.time(); losses = []
    for ep in range(1, EPOCHS + 1):
        scores = model(qs, keys)
        loss = F.cross_entropy(scores, y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
        if ep % 100 == 0:
            acc = float((scores.argmax(-1) == y).float().mean())
            print(f"ep{ep} loss {losses[-1]:.4f} train_slot_acc {acc:.4f}", flush=True)
    res = {"note": "Gate 2c pilot 2 (NOT a gate): token mean + byte-bigram hash slot reader + copy from field; 1 seed; no B/C/D",
           "seed": SEED, "epochs": EPOCHS, "params": sum(p.numel() for p in model.parameters()),
           "elapsed_s": round(time.time() - t0, 2), "train_loss_last100": round(sum(losses[-100:]) / 100, 4),
           "field_tokens": 2185, "splits": {}}
    for split in ("P17", "R15", "clean32", "fam_clean"):
        items = man[split]
        qlist = [toks(it.get("prompt") or it.get("q")) for it in items]
        with torch.no_grad():
            pred = model(qlist, keys).argmax(-1).tolist()
        rows = []
        for it, p in zip(items, pred):
            ans = bytes(answers[p]).decode("utf-8", errors="replace")
            must = it.get("must_contain") or []
            rows.append({"id": it["id"], "q": it.get("prompt") or it.get("q"),
                         "gold": it.get("answer", it.get("a")), "pred_answer": ans,
                         "must_contain": all(m in ans for m in must),
                         "exact": ans.strip() == (it.get("answer", it.get("a")) or "").strip()})
        n = len(rows)
        res["splits"][split] = {"n": n,
                                "must_contain": round(sum(r["must_contain"] for r in rows) / n, 4),
                                "exact": round(sum(r["exact"] for r in rows) / n, 4),
                                "items": rows}
    res["baseline_retrieval_clean32"] = baseline["splits"]["clean32"]["retrieval_must_contain"]
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", {k: {kk: vv for kk, vv in res["splits"][k].items() if kk != "items"} for k in res["splits"]}, flush=True)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
