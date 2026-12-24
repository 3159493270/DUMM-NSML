# -*- coding: utf-8 -*-
"""v34-M3：多模态 memory token 保留的 no_memory / corrupt / no_type 消融。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v34_mm_memory_retention import protos, MAP_A, MAP_B, LB

OUT = os.path.join(HERE, "v34_m3_ablation_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7


def make_batch(P, mode, mapping, n, gen, variant):
    C = len(P[mode]); xs, ts, ys = [], [], []
    for _ in range(n):
        c = int(torch.randint(0, C, (1,), generator=gen))
        if variant == "no_memory":
            ids = [QUERY] + list(P[mode][c]); ty = [MQ] * (1 + len(P[mode][c]))
        else:
            ids = [WRITE]; ty = [MW]
            for j in range(C):
                ids += list(P[mode][j]); ty += [MK] * len(P[mode][j])
                if variant == "corrupt":
                    # 记忆里标签映射随机打乱；query 目标仍是真 mapping[c]
                    pass
                ids.append(LB + (mapping[(j + 1) % C] if variant == "corrupt" else mapping[j])); ty.append(MV)
            ids += [QUERY] + list(P[mode][c]); ty += [MQ] + [MQ] * len(P[mode][c])
        if variant == "no_type":
            ty = [1] * len(ids)
        xs.append(ids); ts.append(ty); ys.append(LB + mapping[c])
    L = max(len(a) for a in xs)
    X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    pos = torch.tensor([len(a) - 1 for a in xs])
    return X, T, torch.tensor(ys), pos


def eval_acc(m, P, mapping, variant):
    m.eval(); ok = n = 0; g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for mode in ("image", "audio"):
            X, T, Y, pos = make_batch(P, mode, mapping, 256, g, variant)
            pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
            ok += int((pred == Y).sum()); n += len(Y)
    return ok / n


def run(variant, seed):
    torch.manual_seed(seed); P = protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    ga = torch.Generator().manual_seed(seed + 10); gb = torch.Generator().manual_seed(seed + 20)
    for _ in range(800):
        for md in ("image", "audio"):
            X, T, Y, pos = make_batch(P, md, MAP_A, 16, ga, variant)
            loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    a0 = eval_acc(m, P, MAP_A, variant)
    for _ in range(800):
        opt.zero_grad(); loss = 0.0
        for md in ("image", "audio"):
            X, T, Y, pos = make_batch(P, md, MAP_B, 16, gb, variant)
            loss = loss + F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
            Xa, Ta, Ya, pa = make_batch(P, md, MAP_A, 8, ga, variant)
            loss = loss + F.cross_entropy(m(Xa, Ta)[torch.arange(len(Xa)), pa], Ya)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return {"A_before": round(a0, 3), "A_after": round(eval_acc(m, P, MAP_A, variant), 3),
            "B_after": round(eval_acc(m, P, MAP_B, variant), 3)}


def main():
    res = {"note": "v34-M3 multimodal memory retention ablations; not AGI", "runs": {}}
    for variant in ("full", "no_memory", "corrupt", "no_type"):
        rs = [run(variant, s) for s in (0, 1, 2)]
        res["runs"][variant] = {"seeds": rs, "mean": {k: round(sum(x[k] for x in rs) / 3, 3) for k in ("A_before", "A_after", "B_after")}}
        print(variant, res["runs"][variant]["mean"], flush=True)
    f = res["runs"]["full"]["mean"]
    passed = f["A_after"] >= 0.80 and f["B_after"] >= 0.80
    for v in ("no_memory", "corrupt", "no_type"):
        passed = passed and res["runs"][v]["mean"]["A_after"] <= 0.55 and res["runs"][v]["mean"]["B_after"] <= 0.55
    res["passed_prereg"] = bool(passed)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
