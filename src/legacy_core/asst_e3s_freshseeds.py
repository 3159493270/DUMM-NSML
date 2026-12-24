# -*- coding: utf-8 -*-
"""E3s：混合 9 类共享 full，全新 seeds 6/7/8，5000 步（完全照 E3o 协议；见 asst-e3s 预注册）。"""
import json, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import get_protos, batch

OUT = os.path.join(HERE, "asst_e3s_results.json")


def run(seed):
    torch.manual_seed(seed); P = get_protos(); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 10)
    t0 = time.time()
    for _ in range(5000):
        X, T, Y, pos = batch(P, 32, g, "full")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        X, T, Y, pos = batch(P, 256, tg, "full"); pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        acc = float((pred == Y).float().mean())
    print("seed", seed, "acc", round(acc, 3), "sec", round(time.time() - t0, 1), flush=True)
    return acc


def main():
    res = {"note": "E3s fresh-seed replication of E3o (mixed shared 5000 steps, seeds 6/7/8); not full E3/AGI",
           "prereg": "asst-e3s-新种子复测预注册-20261221.md", "runs": {}}
    accs = [round(run(s), 3) for s in (6, 7, 8)]
    res["runs"] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
    res["passed_prereg"] = bool(res["runs"]["mean"] >= 0.75 and min(accs) >= 0.70)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
