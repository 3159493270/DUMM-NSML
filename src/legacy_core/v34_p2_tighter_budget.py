# -*- coding: utf-8 -*-
"""v34-P2 预注册：raw-context 预算收紧到 24 token，对比持久记忆检索。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v34_p1_persistent_memory import get_protos

OUT = os.path.join(HERE, "v34_p2_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; LB = 240; BUDGET = 24


def make_episode(P, gen, variant):
    C = len(P); mapping = torch.randperm(C, generator=gen).tolist()
    c = int(torch.randint(0, C, (1,), generator=gen)); q = list(P[c])
    if variant == "full":
        toks = [WRITE] + q + [LB + mapping[c]]; ty = [MW] + [MK] * len(q) + [MV]
    elif variant == "corrupt":
        wrong = (mapping[c] + 1 + int(torch.randint(0, C - 1, (1,), generator=gen))) % C
        toks = [WRITE] + q + [LB + mapping[wrong]]; ty = [MW] + [MK] * len(q) + [MV]
    else:
        allmem = [WRITE]
        for j, p in enumerate(P): allmem += list(p) + [LB + mapping[j]]
        toks = allmem[:BUDGET]; ty = [MW] + [MK] * 16; ty = ty[:len(toks)]
    toks += [QUERY] + q; ty += [MQ] + [MQ] * len(q)
    return toks, ty, int(LB + mapping[c])


def batch_ep(P, n, gen, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        a, b, y = make_episode(P, gen, variant); xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def eval_acc(m, P, variant, seed=777, n=256):
    m.eval(); g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        X, T, Y, pos = batch_ep(P, n, g, variant)
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        return float((pred == Y).float().mean())


def run(variant, seed):
    torch.manual_seed(seed); P = get_protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(800):
        X, T, Y, pos = batch_ep(P, 32, g, variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return eval_acc(m, P, variant)


def main():
    res = {"note": "v34-P2 raw-context budget 24 vs persistent memory retrieval; not AGI", "runs": {}}
    for variant in ("full", "raw_context", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (0, 1, 2)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; r = res["runs"]["raw_context"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and r <= 0.50 and f - r >= 0.30 and c <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
