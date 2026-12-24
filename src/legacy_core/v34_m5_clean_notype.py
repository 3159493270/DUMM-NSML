# -*- coding: utf-8 -*-
"""v34-M5：干净 no_type（去掉 WRITE/QUERY 标记和角色 type）的多模态 A→B 保留。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v34_mm_memory_retention import protos

OUT = os.path.join(HERE, "v34_m5_clean_notype_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; BASE = {"A": 240, "B": 243}


def make_batch(P, n, gen, phase, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        mode = "image" if int(torch.randint(0, 2, (1,), generator=gen)) == 0 else "audio"
        C = len(P[mode]); c = int(torch.randint(0, C, (1,), generator=gen))
        perm = torch.randperm(C, generator=gen).tolist(); base = BASE[phase]
        if variant == "clean_no_type":
            ids, ty = [], []
            for j in range(C):
                ids += list(P[mode][j]) + [base + perm[j]]; ty += [1] * (len(P[mode][j]) + 1)
            ids += list(P[mode][c]); ty += [1] * len(P[mode][c])
        else:
            ids = [WRITE]; ty = [MW]
            for j in range(C):
                ids += list(P[mode][j]); ty += [MK] * len(P[mode][j]); ids.append(base + perm[j]); ty.append(MV)
            ids += [QUERY] + list(P[mode][c]); ty += [MQ] + [MQ] * len(P[mode][c])
        xs.append(ids); ts.append(ty); ys.append(base + perm[c])
    L = max(len(a) for a in xs)
    X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def eval_acc(m, P, phase, variant, n=256, seed=777):
    m.eval(); g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        X, T, Y, pos = make_batch(P, n, g, phase, variant)
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        return float((pred == Y).float().mean())


def run(variant, seed):
    torch.manual_seed(seed); P = protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    gA = torch.Generator().manual_seed(seed + 10); gB = torch.Generator().manual_seed(seed + 20); gR = torch.Generator().manual_seed(seed + 30)
    for _ in range(600):
        X, T, Y, pos = make_batch(P, 32, gA, "A", variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    a0 = eval_acc(m, P, "A", variant)
    for _ in range(600):
        X, T, Y, pos = make_batch(P, 32, gB, "B", variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        Xa, Ta, Ya, pa = make_batch(P, 16, gR, "A", variant)
        loss = loss + F.cross_entropy(m(Xa, Ta)[torch.arange(len(Xa)), pa], Ya)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return {"A_before": round(a0, 3), "A_after": round(eval_acc(m, P, "A", variant), 3),
            "B_after": round(eval_acc(m, P, "B", variant), 3)}


def main():
    res = {"note": "v34-M5 clean no_type (no markers, no types) multimodal A->B retention; not AGI", "runs": {}}
    for variant in ("full", "clean_no_type"):
        rs = [run(variant, s) for s in (0, 1, 2)]
        res["runs"][variant] = {"seeds": rs, "mean": {k: round(sum(x[k] for x in rs) / 3, 3) for k in ("A_before", "A_after", "B_after")}}
        print(variant, res["runs"][variant]["mean"], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["clean_no_type"]["mean"]
    res["passed_prereg"] = bool(f["A_after"] >= 0.75 and f["B_after"] >= 0.75 and c["A_after"] <= 0.50 and c["B_after"] <= 0.50)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
