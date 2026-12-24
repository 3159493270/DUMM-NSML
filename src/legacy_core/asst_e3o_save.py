# -*- coding: utf-8 -*-
"""asst_e3o_save.py — 补“身体”：重跑 E3o（混合 9 类 shared，seeds 3/4/5，5000 步），
把三个 seed 的权重存下来（E3o 原跑没存权重，只有成绩单）。协议与原 v52b 完全一致。
输出：asst_e3o_weights_seed{3,4,5}.pt；asst_e3o_save_results.json
"""
import json, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import get_protos, batch

OUT = os.path.join(HERE, "asst_e3o_save_results.json")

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
        X, T, Y, pos = batch(P, 256, tg, "full")
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        acc = round(float((pred == Y).float().mean()), 3)
    w = os.path.join(HERE, f"asst_e3o_weights_seed{seed}.pt")
    torch.save({"state_dict": m.state_dict(), "seed": seed, "steps": 5000,
                "protocol": "E3o mixed 9-class shared 5000 steps; batch 32; lr 1e-3; Adam; clip 1.0",
                "acc": acc, "params": sum(p.numel() for p in m.parameters())}, w)
    return {"seed": seed, "acc": acc, "elapsed_s": round(time.time() - t0, 1), "weights": w}

def main():
    res = {"note": "E3o retrain + save weights (the 'body' for the scorecard); protocol identical to v52b_e3o_5000.py",
           "runs": []}
    for s in (3, 4, 5):
        r = run(s); res["runs"].append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    accs = [r["acc"] for r in res["runs"]]
    res["accs"] = accs; res["mean"] = round(sum(accs) / 3, 3)
    res["passed_prereg"] = bool(res["mean"] >= 0.75 and min(accs) >= 0.70)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
