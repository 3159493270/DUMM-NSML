# -*- coding: utf-8 -*-
"""E3g：shared vs modality adapter 同 seeds/同 lr/同步数的稳定化对比。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v43b_e3a_fixed_corrupt import get_protos, batch
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v44_e3d_modality_adapter import AdapterGPT

OUT = os.path.join(HERE, "v47_e3g_results.json")


def run(model_cls, seed):
    torch.manual_seed(seed); P = get_protos(); m = model_cls(); opt = torch.optim.Adam(m.parameters(), lr=0.0005)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(1500):
        X, T, Y, pos = batch(P, 32, g, "full")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, "full"); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
    return float((pred == Y).float().mean())


def main():
    res = {"note": "E3g same-condition shared vs modality adapter; lr .0005, 1500 steps, seeds 6/7/8; not AGI", "runs": {}}
    for name, cls in (("shared", UnifiedTokenGPT), ("adapter", AdapterGPT)):
        accs = [round(run(cls, s), 3) for s in (6, 7, 8)]
        res["runs"][name] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(name, res["runs"][name], flush=True)
    sh = res["runs"]["shared"]; ad = res["runs"]["adapter"]
    res["passed_prereg"] = bool(sh["mean"] >= ad["mean"] - 0.05 and sh["mean"] >= 0.75 and min(sh["accs"]) >= 0.70)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
