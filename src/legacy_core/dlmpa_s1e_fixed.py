# -*- coding: utf-8 -*-
"""DLMPA-S1e: fixed16/fixed62 controls on 12-class task to separate structural gain from capacity.
Reuses S1c 12-class data/model; no grow/prune; 3000 steps/phase; 3 seeds; CPU.
Pre-registered: DLMPA-S1e-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_s1c_12class as S1C

OUT = os.path.join(HERE, "dlmpa_s1e_results.json")
SEEDS = S1C.SEEDS
VARIANTS = {"fixed16": 16, "fixed62": 62}


def run(seed, n_active, device):
    torch.manual_seed(seed)
    m = S1C.StructuralMLP(plastic=False).to(device)
    with torch.no_grad():
        m.region.active.zero_()
        m.region.active[:n_active] = True
    opt = torch.optim.Adam(m.parameters(), lr=S1C.LR)
    maps = [torch.randperm(S1C.NCLS, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    for pi, (pid, mapping) in enumerate(zip(S1C.PHASES, maps)):
        m.train()
        for step in range(S1C.STEPS):
            gen = torch.Generator().manual_seed(seed + 100000 * pi + step)
            if pi > 0:
                Xc, Yc = S1C.make_batch([mapping], [pid], S1C.BATCH // 2, gen)
                old = torch.randint(0, pi, (1,), generator=torch.Generator().manual_seed(seed + 200000 + step)).item()
                Xo, Yo = S1C.make_batch([maps[old]], [S1C.PHASES[old]], S1C.BATCH // 2, gen)
                X = torch.cat([Xc, Xo], 0).to(device); Y = torch.cat([Yc, Yo], 0).to(device)
            else:
                X, Y = S1C.make_batch([mapping], [pid], S1C.BATCH, gen); X = X.to(device); Y = Y.to(device)
            logits, h = m(X)
            loss = F.cross_entropy(logits, Y)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
    final = [S1C.eval_phase(m, S1C.PHASES[j], maps[j], device) for j in range(3)]
    return {"seed": seed, "n_active": n_active, "abc": final, "mean_ABC": round(sum(final) / 3, 4)}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-S1e fixed16/fixed62 controls on S1c 12-class task; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-S1e-预注册-20261221.md", "device": str(device), "seeds": SEEDS, "runs": {v: [] for v in VARIANTS}}
    for v, n in VARIANTS.items():
        for s in SEEDS:
            r = run(s, n, device); res["runs"][v].append(r)
            print("DONE", v, s, {"mean_ABC": r["mean_ABC"]}, flush=True)
    res["mean_by_variant"] = {v: round(sum(r["mean_ABC"] for r in res["runs"][v]) / len(SEEDS), 4) for v in VARIANTS}
    # 引用 S1c 的 plastic/fixed32 结果
    ref_path = os.path.join(HERE, "dlmpa_s1c_results.json")
    ref = json.load(open(ref_path, encoding="utf-8"))
    plastic_mean = round(sum(r["mean_ABC"] for r in ref["runs"]["plastic"]) / len(SEEDS), 4)
    fixed32_mean = round(sum(r["mean_ABC"] for r in ref["runs"]["fixed32"]) / len(SEEDS), 4)
    res["ref_s1c"] = {"plastic62_mean": plastic_mean, "fixed32_mean": fixed32_mean}
    res["structural_advantage"] = bool(plastic_mean >= .60 and plastic_mean >= max(fixed32_mean, res["mean_by_variant"]["fixed62"]) + .05)
    res["conclusion"] = "structural_advantage" if res["structural_advantage"] else "no_structural_advantage_or_capacity_only"
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
