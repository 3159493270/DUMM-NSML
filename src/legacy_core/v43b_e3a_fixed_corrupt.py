# -*- coding: utf-8 -*-
"""E3b：修正 corrupt（独立随机置换）+ 1200 步；文本+图像+音频+memory token。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v43_e3a_text_img_aud_memory import get_protos, LB, WRITE, QUERY, MW, MK, MV, MQ

OUT = os.path.join(HERE, "v43b_e3b_results.json")


def make_ep(P, gen, variant):
    C = len(P); mapping = torch.randperm(C, generator=gen).tolist(); c = int(torch.randint(0, C, (1,), generator=gen))
    if variant == "full":
        ids = [WRITE]; ty = [MW]
        for j, (p, pt) in enumerate(P):
            ids += list(p); ty += [MK] * len(p); ids.append(LB + mapping[j]); ty.append(MV)
        ids += [QUERY] + list(P[c][0]); ty += [MQ] + [MQ] * len(P[c][0])
    elif variant == "corrupt":
        # 独立随机标签置换（与真 mapping 无关）
        other = torch.randperm(C, generator=gen).tolist()
        ids = [WRITE]; ty = [MW]
        for j, (p, pt) in enumerate(P):
            ids += list(p); ty += [MK] * len(p); ids.append(LB + other[j]); ty.append(MV)
        ids += [QUERY] + list(P[c][0]); ty += [MQ] + [MQ] * len(P[c][0])
    else:
        ids = [QUERY] + list(P[c][0]); ty = [MQ] * (1 + len(P[c][0]))
    return ids, ty, LB + mapping[c]


def batch(P, n, gen, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        a, b, y = make_ep(P, gen, variant); xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def run(variant, seed):
    torch.manual_seed(seed); P = get_protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1200):
        X, T, Y, pos = batch(P, 32, g, variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, variant)
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        return float((pred == Y).float().mean())


def main():
    res = {"note": "E3b fixed corrupt + 1200 steps; text+image+audio+memory; not full E3/AGI", "runs": {}}
    for variant in ("full", "no_memory", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (0, 1, 2)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; nm = res["runs"]["no_memory"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.75 and nm <= 0.35 and c <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
