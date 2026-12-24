# -*- coding: utf-8 -*-
"""v34-N2 合并：真实字符 memory token 接入统一骨架 UnifiedTokenGPT，做 A→B 保留。"""
import json, os, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v34_minimal_unified_prototype import UnifiedTokenGPT
from n2_real_char_memtoken import body, chars, stoi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "v34_n2_merge_results.json")
V = 256; WRITE = 250; QUERY = 251
MW, MK, MV, MQ = 4, 5, 6, 7


def make_facts(text, n, exclude=()):
    mapping = {}
    for i in range(len(text) - 1):
        c = text[i]
        if c in exclude or c not in stoi or c in mapping:
            continue
        mapping[c] = text[i + 1]
        if len(mapping) >= n: break
    keys = list(mapping.keys())
    return keys, mapping


def make_batch(keys, mapping, n, gen):
    xs, ts, ys = [], [], []
    for _ in range(n):
        q = keys[torch.randint(0, len(keys), (1,), generator=gen).item()]
        ids = [WRITE] + [stoi[x] for k in keys for x in (k, mapping[k])] + [QUERY, stoi[q]]
        ty = [MW] + [MK, MV] * len(keys) + [MQ, MQ]
        xs.append(ids); ts.append(ty); ys.append(stoi[mapping[q]])
    return torch.tensor(xs), torch.tensor(ts), torch.tensor(ys)


def acc(m, keys, mapping, gen):
    m.eval(); x, t, y = make_batch(keys, mapping, 256, gen)
    with torch.no_grad(): return float((m(x, t)[:, -1].argmax(-1) == y).float().mean())


def run(mode, seed):
    torch.manual_seed(seed)
    gA = torch.Generator().manual_seed(seed + 1); gB = torch.Generator().manual_seed(seed + 2)
    ka, ma = make_facts(body[36000:54000], 8)
    kb, mb = make_facts(body[72000:90000], 8, exclude=set(ka))
    m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.002)
    for _ in range(600):
        x, t, y = make_batch(ka, ma, 32, gA)
        opt.zero_grad(); loss = F.cross_entropy(m(x, t)[:, -1], y); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    a0 = acc(m, ka, ma, gA)
    ga = torch.Generator().manual_seed(seed + 4); gb = torch.Generator().manual_seed(seed + 3)
    for _ in range(600):
        xb, tb, yb = make_batch(kb, mb, 32, gb)
        loss = F.cross_entropy(m(xb, tb)[:, -1], yb)
        if mode == "replay":
            xa, ta, ya = make_batch(ka, ma, 16, ga)
            loss = loss + F.cross_entropy(m(xa, ta)[:, -1], ya)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return {"A_before": round(a0, 3), "A_after": round(acc(m, ka, ma, ga), 3),
            "B_after": round(acc(m, kb, mb, gb), 3)}, m


def main():
    res = {"note": "v34 unified skeleton + N2 real-char memory token A->B; not AGI", "runs": {}}
    model = None
    for mode in ("no_replay", "replay"):
        rs = []
        for s in (0, 1, 2):
            r, m = run(mode, s); rs.append(r)
            if mode == "replay" and s == 0: model = m
        res["runs"][mode] = {"seeds": rs, "mean": {k: round(sum(x[k] for x in rs) / 3, 3) for k in ("A_before", "A_after", "B_after")}}
        print(mode, res["runs"][mode]["mean"], flush=True)
    rp = res["runs"]["replay"]["mean"]; nr = res["runs"]["no_replay"]["mean"]
    res["verdict"] = {"replay_ok": rp["A_after"] >= 0.90 and rp["B_after"] >= 0.90,
                      "forgetting_observed": nr["A_after"] < nr["A_before"] - 0.10}
    if model is not None:
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(HERE, "v34_n2_merge_weights.pt"))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    main()
