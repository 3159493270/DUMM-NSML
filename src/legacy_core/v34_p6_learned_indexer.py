# -*- coding: utf-8 -*-
"""v34-P6 预注册：学习 embedding 检索器替代手工余弦，再做 P5 协议。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v34_p5_heldout_retrieval import load_all, make_mem, make_episode, batch_ep, tokvec

OUT = os.path.join(HERE, "v34_p6_learned_indexer_results.json")
WRITE = 250; QUERY = 251; MW, MK, MV, MQ = 4, 5, 6, 7; LB = 240; RAW_BUDGET = 16


class Indexer(nn.Module):
    def __init__(self):
        super().__init__(); self.E = nn.Embedding(256, 32)
    def pool(self, ids):
        return self.E(torch.tensor(ids, dtype=torch.long)).mean(0)
    def logits(self, q, protos):
        qv = F.normalize(self.pool(q), dim=0)
        pv = torch.stack([F.normalize(self.pool(p), dim=0) for p in protos])
        return (qv @ pv.t()) * 10.0


def train_indexer(protos, proto_lab, tr, seed):
    torch.manual_seed(seed + 1000); idx = Indexer(); opt = torch.optim.Adam(idx.parameters(), lr=0.01)
    g = torch.Generator().manual_seed(seed + 2000)
    for _ in range(800):
        batch = [tr[int(torch.randint(0, len(tr), (1,), generator=g))] for _ in range(32)]
        loss = 0.0
        for q, lab in batch:
            tgt = proto_lab.index(lab)
            loss = loss + F.cross_entropy(idx.logits(q, protos)[None], torch.tensor([tgt]))
        opt.zero_grad(); loss.backward(); opt.step()
    idx.eval()
    with torch.no_grad():
        ok = sum(int(int(idx.logits(q, protos).argmax()) == proto_lab.index(lab)) for q, lab in load_all()[3])
    return idx, ok / len(load_all()[3])


def retrieve_idx(idx, q, protos):
    with torch.no_grad(): return int(idx.logits(q, protos).argmax())


def make_ep(idx, protos, proto_lab, samples, gen, variant):
    q, lab = samples[int(torch.randint(0, len(samples), (1,), generator=gen))]
    C = 6; mapping = torch.randperm(C, generator=gen).tolist(); c = proto_lab.index(lab)
    j = retrieve_idx(idx, q, protos)
    if variant == "full":
        ids = [WRITE] + list(protos[j]) + [LB + mapping[j]] + [QUERY] + list(q)
        ty = [MW] + [MK] * len(protos[j]) + [MV] + [MQ] + [MQ] * len(q)
    elif variant == "corrupt":
        w = (j + 1 + int(torch.randint(0, C - 1, (1,), generator=gen))) % C
        ids = [WRITE] + list(protos[j]) + [LB + mapping[w]] + [QUERY] + list(q)
        ty = [MW] + [MK] * len(protos[j]) + [MV] + [MQ] + [MQ] * len(q)
    else:
        mi, mt = make_mem(protos, proto_lab, mapping)
        ids = mi[:RAW_BUDGET] + [QUERY] + list(q); ty = mt[:RAW_BUDGET] + [MQ] + [MQ] * len(q)
    return ids, ty, LB + mapping[c]


def batch_ep_idx(idx, protos, proto_lab, samples, n, gen, variant):
    xs, ts, ys = [], [], []
    for _ in range(n):
        a, b, y = make_ep(idx, protos, proto_lab, samples, gen, variant); xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def run(variant, seed):
    protos, plab, tr, te = load_all(); idx, itop = train_indexer(protos, plab, tr, seed)
    torch.manual_seed(seed); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1200):
        X, T, Y, pos = batch_ep_idx(idx, protos, plab, tr, 32, g, variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        X, T, Y, pos = batch_ep_idx(idx, protos, plab, te, 240, tg, variant)
        acc = float((m(X, T)[torch.arange(len(X)), pos].argmax(-1) == Y).float().mean())
    return acc, itop


def main():
    res = {"note": "v34-P6 learned embedding indexer + held-out memory retrieval; not AGI", "runs": {}}
    for variant in ("full", "raw_context", "corrupt"):
        rs = [run(variant, s) for s in (0, 1, 2)]
        accs = [round(x[0], 3) for x in rs]; tops = [round(x[1], 3) for x in rs]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3),
                                "indexer_top1": tops, "indexer_mean": round(sum(tops) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; r = res["runs"]["raw_context"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    it = res["runs"]["full"]["indexer_mean"]
    res["passed_prereg"] = bool(f >= 0.75 and r <= 0.35 and f - r >= 0.30 and c <= 0.45 and it >= 0.70)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
