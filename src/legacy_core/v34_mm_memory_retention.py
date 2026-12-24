# -*- coding: utf-8 -*-
"""v34-M2 预注册：多模态 memory token 的 A→B 保留（固定 A/B 映射）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v34_mm_memory_class import load, CLASS_BASE

OUT = os.path.join(HERE, "v34_mm_memory_retention_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; LB = 240
MAP_A = [0, 1, 2]; MAP_B = [2, 0, 1]


def protos():
    tr = load("train"); out = {}
    for mode in ("image", "audio"):
        by = {}
        for ids, typ, lab in tr[mode]: by.setdefault(lab, ids)
        out[mode] = [by[l] for l in sorted(by)][:3]
    return out


def make_batch(P, mode, mapping, n, gen, variant="full"):
    C = len(P[mode]); xs, ts, ys = [], [], []
    for _ in range(n):
        c = int(torch.randint(0, C, (1,), generator=gen))
        if variant == "full":
            ids = [WRITE]; ty = [MW]
            for j in range(C):
                ids += list(P[mode][j]); ty += [MK] * len(P[mode][j]); ids.append(LB + mapping[j]); ty.append(MV)
            ids += [QUERY] + list(P[mode][c]); ty += [MQ] + [MQ] * len(P[mode][c])
        elif variant == "no_memory":
            ids = [QUERY] + list(P[mode][c]); ty = [MQ] * (1 + len(P[mode][c]))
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


def run(mode, seed):
    torch.manual_seed(seed); P = protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    ga = torch.Generator().manual_seed(seed + 10); gb = torch.Generator().manual_seed(seed + 20)
    for _ in range(800):
        for md in ("image", "audio"):
            X, T, Y, pos = make_batch(P, md, MAP_A, 16, ga)
            loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    a0 = eval_acc(m, P, MAP_A, "full")
    for _ in range(800):
        opt.zero_grad(); loss = 0.0
        for md in ("image", "audio"):
            X, T, Y, pos = make_batch(P, md, MAP_B, 16, gb)
            loss = loss + F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
            if mode == "replay":
                Xa, Ta, Ya, pa = make_batch(P, md, MAP_A, 8, ga)
                loss = loss + F.cross_entropy(m(Xa, Ta)[torch.arange(len(Xa)), pa], Ya)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return {"A_before": round(a0, 3), "A_after": round(eval_acc(m, P, MAP_A, "full"), 3),
            "B_after": round(eval_acc(m, P, MAP_B, "full"), 3)}, m


def main():
    res = {"note": "v34-M2 multimodal memory-token A->B retention; not AGI", "runs": {}}
    model = None
    for mode in ("no_replay", "replay"):
        rs = []
        for s in (0, 1, 2):
            r, m = run(mode, s); rs.append(r)
            if mode == "replay" and s == 0: model = m
        res["runs"][mode] = {"seeds": rs, "mean": {k: round(sum(x[k] for x in rs) / 3, 3) for k in ("A_before", "A_after", "B_after")}}
        print(mode, res["runs"][mode]["mean"], flush=True)
    rp = res["runs"]["replay"]["mean"]; nr = res["runs"]["no_replay"]["mean"]
    res["verdict"] = {"replay_ok": rp["A_after"] >= 0.80 and rp["B_after"] >= 0.80,
                      "forgetting_observed": nr["A_after"] < nr["A_before"] - 0.10}
    if model is not None:
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(HERE, "v34_m2_weights.pt"))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    main()
