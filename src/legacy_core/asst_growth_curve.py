# -*- coding: utf-8 -*-
"""成长曲线：E3 混模态 shared full，500 步一评（seed 4 + 全新 seed 6），落 asst_growth_curve.json。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import get_protos, batch

OUT = os.path.join(HERE, "asst_growth_curve.json")

def eval_acc(m, P):
    m.eval(); tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, "full")
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        acc = float((pred == Y).float().mean())
    m.train(); return acc

def curve(seed):
    torch.manual_seed(seed); P = get_protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    pts = [{"step": 0, "acc": round(eval_acc(m, P), 3), "loss": None}]
    for step in range(1, 5001):
        X, T, Y, pos = batch(P, 32, g, "full")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            acc = eval_acc(m, P)
            pts.append({"step": step, "acc": round(acc, 3), "loss": round(float(loss), 3)})
            print("seed", seed, "step", step, "acc", round(acc, 3), "loss", round(float(loss), 3), flush=True)
    return pts

def main():
    res = {"note": "growth curve E3 mixed shared full; eval every 500 steps; seed 4 + fresh seed 6; not AGI",
           "prereg": "asst-growth-curve-pre-registration-20261221.md",
           "curves": {}}
    for s in (4, 6):
        res["curves"][str(s)] = curve(s)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("saved", OUT, flush=True)

if __name__ == "__main__":
    main()
