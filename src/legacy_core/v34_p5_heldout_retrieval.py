# -*- coding: utf-8 -*-
"""v34-P5 预注册：held-out 真实样本 + 记忆块检索（query 不再是原型本身）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v34_mm_memory_class import load

OUT = os.path.join(HERE, "v34_p5_heldout_retrieval_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; LB = 240; RAW_BUDGET = 16


def load_all():
    tr = load("train"); te = load("test"); protos = []; proto_lab = []
    for mode in ("image", "audio"):
        by = {}
        for ids, typ, lab in tr[mode]: by.setdefault(lab, ids)
        for lab in sorted(by): protos.append(by[lab]); proto_lab.append(lab)
    all_tr = [(ids, lab) for mode in ("image", "audio") for ids, _, lab in tr[mode]]
    all_te = [(ids, lab) for mode in ("image", "audio") for ids, _, lab in te[mode]]
    return protos, proto_lab, all_tr, all_te


def tokvec(ids):
    v = torch.zeros(256); 
    for x in ids: v[int(x)] += 1.0
    return v / max(1.0, float(v.norm()))


def retrieve(q, protos):
    qv = tokvec(q); best, bi = -1.0, 0
    for j, p in enumerate(protos):
        s = float(torch.dot(qv, tokvec(p)))
        if s > best: best, bi = s, j
    return bi


def make_mem(protos, proto_lab, mapping):
    ids = [WRITE]; ty = [MW]
    for j, p in enumerate(protos):
        ids += list(p); ty += [MK] * len(p); ids.append(LB + mapping[j]); ty.append(MV)
    return ids, ty


def make_episode(protos, proto_lab, samples, gen, variant):
    q, lab = samples[int(torch.randint(0, len(samples), (1,), generator=gen))]
    C = 6; mapping = torch.randperm(C, generator=gen).tolist()
    c = proto_lab.index(lab) if lab in proto_lab else 0
    j = retrieve(q, protos)
    if variant == "full":
        ids = [WRITE] + list(protos[j]) + [LB + mapping[j]] + [QUERY] + list(q)
        ty = [MW] + [MK] * len(protos[j]) + [MV] + [MQ] + [MQ] * len(q)
    elif variant == "corrupt":
        w = (j + 1 + int(torch.randint(0, C - 1, (1,), generator=gen))) % C
        ids = [WRITE] + list(protos[j]) + [LB + mapping[w]] + [QUERY] + list(q)
        ty = [MW] + [MK] * len(protos[j]) + [MV] + [MQ] + [MQ] * len(q)
    else:
        mi, mt = make_mem(protos, proto_lab, mapping)
        ids = mi[:RAW_BUDGET] + [QUERY] + list(q)
        ty = mt[:RAW_BUDGET] + [MQ] + [MQ] * len(q)
        j = j  # 不用于 raw
    return ids, ty, LB + mapping[c]


def batch_ep(protos, proto_lab, samples, n, gen, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        a, b, y = make_episode(protos, proto_lab, samples, gen, variant); xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def run(variant, seed):
    torch.manual_seed(seed); protos, plab, tr, te = load_all()
    m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1200):
        X, T, Y, pos = batch_ep(protos, plab, tr, 32, g, variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); ok = n = 0; tg = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        X, T, Y, pos = batch_ep(protos, plab, te, 240, tg, variant)
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        ok = int((pred == Y).sum()); n = len(Y)
    # 单独测检索器的 held-out top-1
    ret_ok = 0
    for q, lab in te:
        j = retrieve(q, protos)
        ret_ok += int(plab[j] == lab)
    return ok / n, ret_ok / max(1, len(te))


def main():
    res = {"note": "v34-P5 held-out real samples + memory-block retrieval; not AGI", "runs": {}}
    for variant in ("full", "raw_context", "corrupt"):
        rs = [run(variant, s) for s in (0, 1, 2)]
        accs = [round(x[0], 3) for x in rs]; rets = [round(x[1], 3) for x in rs]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3),
                                "retrieval_top1": rets, "retrieval_mean": round(sum(rets) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; r = res["runs"]["raw_context"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.75 and r <= 0.35 and f - r >= 0.30 and c <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
