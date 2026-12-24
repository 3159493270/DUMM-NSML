# -*- coding: utf-8 -*-
"""E3q：E3o 同条件 5000 步 no_memory / corrupt 对照。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import get_protos, batch

OUT = os.path.join(HERE, "v54_e3q_results.json")


def run(variant, seed):
    torch.manual_seed(seed); P = get_protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(5000):
        X, T, Y, pos = batch(P, 32, g, variant)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, variant); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        return float((pred == Y).float().mean())


def main():
    res = {"note": "E3q controls 5000 steps same E3o condition; not full E3/AGI", "runs": {}}
    for variant in ("no_memory", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (3, 4, 5)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    nm = res["runs"]["no_memory"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(nm <= 0.35 and c <= 0.45)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
