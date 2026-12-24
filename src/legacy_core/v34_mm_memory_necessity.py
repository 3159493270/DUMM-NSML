# -*- coding: utf-8 -*-
"""v34 多模态 memory 必要性：新标签映射只在 memory token 里（query alone/chance）。"""
import json, os, sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v34_mm_memory_class import load, CLASS_BASE

OUT = os.path.join(HERE, "v34_mm_memory_necessity_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; LABEL_BASE = 240
CLS_TYPES = [3, 3, 3]  # 占位未用


def get_protos():
    tr = load("train"); protos = {}
    for mode in ("image", "audio"):
        labs = sorted(set(lab for _, _, lab in tr[mode]))
        by = {}
        for ids, typ, lab in tr[mode]: by.setdefault(lab, ids)
        protos[mode] = [by[l] for l in labs]
    return protos


def make_batch(protos, mode, n, gen, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        p = protos[mode]
        C = len(p)
        mapping = torch.randperm(C, generator=gen).tolist()  # class -> output label idx
        c = int(torch.randint(0, C, (1,), generator=gen))
        if variant == "full":
            ids = [WRITE]; ty = [MW]
            for j in range(C):
                ids += list(p[j]); ty += [MK] * len(p[j])
                ids.append(LABEL_BASE + mapping[j]); ty.append(MV)
            ids += [QUERY] + list(p[c]); ty += [MQ] + [MQ] * len(p[c])
            y = LABEL_BASE + mapping[c]
        elif variant == "corrupt":
            # 记忆里 value 打乱，query 的正确答案仍是 mapping[c]
            perm = torch.randperm(C, generator=gen).tolist()
            ids = [WRITE]; ty = [MW]
            for j in range(C):
                ids += list(p[j]); ty += [MK] * len(p[j])
                ids.append(LABEL_BASE + mapping[perm[j]]); ty.append(MV)
            ids += [QUERY] + list(p[c]); ty += [MQ] + [MQ] * len(p[c])
            y = LABEL_BASE + mapping[c]
        else:
            ids = [QUERY] + list(p[c]); ty = [MQ] * (1 + len(p[c]))
            y = LABEL_BASE + mapping[c]
        xs.append(ids); ts.append(ty); ys.append(y)
    L = max(len(a) for a in xs)
    X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    pos = torch.tensor([len(a) - 1 for a in xs])
    return X, T, torch.tensor(ys), pos


def run(variant, seed):
    torch.manual_seed(seed); protos = get_protos(); g = torch.Generator().manual_seed(seed + 10)
    m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    for step in range(1500):
        mode = "image" if step % 2 == 0 else "audio"
        X, T, Y, pos = make_batch(protos, mode, 32, g, variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); ok = n = 0
    with torch.no_grad():
        tg = torch.Generator().manual_seed(seed + 999)
        for mode in ("image", "audio"):
            X, T, Y, pos = make_batch(protos, mode, 256, tg, variant)
            pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
            ok += int((pred == Y).sum()); n += len(Y)
    return ok / n


def main():
    res = {"note": "v34 multimodal memory necessity (random label mapping only in memory); not AGI", "runs": {}}
    for v in ("full", "no_memory", "corrupt"):
        accs = [round(run(v, s), 3) for s in (0, 1, 2)]
        res["runs"][v] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(v, res["runs"][v], flush=True)
    f = res["runs"]["full"]["mean"]; nm = res["runs"]["no_memory"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["verdict"] = {"passed_prereg": bool(f >= 0.80 and nm <= 0.45 and c <= 0.45), "full": f, "no_memory": nm, "corrupt": c}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    main()
