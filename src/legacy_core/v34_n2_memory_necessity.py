# -*- coding: utf-8 -*-
"""v34-N2 记忆必要性对照：full vs no_memory vs corrupt。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_merge_real_char import make_facts, make_batch, UnifiedTokenGPT, body, stoi, MW, MK, MV, MQ, WRITE, QUERY

OUT = os.path.join(HERE, "v34_n2_memory_necessity_results.json")


def build(req, keys, mapping, n, gen, mode):
    xs, ts, ys = [], [], []
    for _ in range(n):
        q = keys[torch.randint(0, len(keys), (1,), generator=gen).item()]
        if mode == "full":
            ids = [WRITE] + [stoi[x] for k in keys for x in (k, mapping[k])] + [QUERY, stoi[q]]
            ty = [MW] + [MK, MV] * len(keys) + [MQ, MQ]
        elif mode == "no_memory":
            ids = [QUERY, stoi[q]]; ty = [MQ, MQ]
        else:  # corrupt: shuffle values among memory positions
            perm = torch.randperm(len(keys), generator=gen).tolist()
            ids = [WRITE] + [stoi[x] for k, p in zip(keys, perm) for x in (k, keys[p] and mapping[keys[p]])] + [QUERY, stoi[q]]
            ty = [MW] + [MK, MV] * len(keys) + [MQ, MQ]
        xs.append(ids); ts.append(ty); ys.append(stoi[mapping[q]])
    m = max(len(a) for a in xs)
    X = torch.full((n, m), 252, dtype=torch.long); T = torch.zeros((n, m), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    pos = torch.tensor([len(a) - 1 for a in xs])
    return X, T, torch.tensor(ys), pos


def run(mode, seed):
    torch.manual_seed(seed)
    gA = torch.Generator().manual_seed(seed + 1); gB = torch.Generator().manual_seed(seed + 2)
    ka, ma = make_facts(body[36000:54000], 8)
    kb, mb = make_facts(body[72000:90000], 8, exclude=set(ka))
    m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.002)
    for phase, (keys, mapping, g) in enumerate(((ka, ma, gA), (kb, mb, gB))):
        for _ in range(600):
            X, T, Y, pos = build(None, keys, mapping, 32, g, mode)
            logits = m(X, T)[torch.arange(len(X)), pos]
            loss = F.cross_entropy(logits, Y)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); ok = n = 0
    with torch.no_grad():
        for keys, mapping, g in ((ka, ma, torch.Generator().manual_seed(seed + 50)), (kb, mb, torch.Generator().manual_seed(seed + 60))):
            X, T, Y, pos = build(None, keys, mapping, 256, g, mode)
            pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
            ok += int((pred == Y).sum()); n += len(Y)
    return ok / n


def main():
    res = {"note": "v34-N2 memory necessity controls; not AGI", "runs": {}}
    for mode in ("full", "no_memory", "corrupt"):
        accs = [round(run(mode, s), 3) for s in (0, 1, 2)]
        res["runs"][mode] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(mode, res["runs"][mode], flush=True)
    full = res["runs"]["full"]["mean"]; nm = res["runs"]["no_memory"]["mean"]; cor = res["runs"]["corrupt"]["mean"]
    res["verdict"] = {"passed_prereg": bool(full >= 0.90 and nm <= 0.30 and cor <= 0.30), "full": full, "no_memory": nm, "corrupt": cor}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    main()
