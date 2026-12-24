# -*- coding: utf-8 -*-
"""DLMPA-R3: slow ΔW and replay necessity in the R2b readout-phase setup.
Pre-registered: DLMPA-R3-预注册-20261221.md. Toy; not full architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min2 as M
import dlmpa_r2b as R2B

OUT = os.path.join(HERE, "dlmpa_r3_results.json")
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["full", "no_replay", "frozen", "all_update_replay"]
STEPS, BATCH, LR = 150, 16, 1e-3


def run(variant, seed, device):
    torch.manual_seed(seed)
    model = M.DLMPA2Model().to(device)
    if variant == "all_update_replay":
        for p in model.parameters(): p.requires_grad = True
    else:
        M.freeze_base(model)
    opt = None
    if variant != "frozen":
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=LR)
    g = torch.Generator().manual_seed(seed + 7)
    maps = [torch.randperm(4, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    hist = []
    for pi, (pid, mapping) in enumerate(zip(M.PHASES, maps)):
        if variant != "frozen":
            model.train()
            for step in range(STEPS):
                if variant in ("full", "all_update_replay") and pi > 0:
                    Xc, Yc = R2B.make_batch([mapping], [pid], BATCH // 2, g)
                    old = torch.randint(0, pi, (1,), generator=g).item()
                    Xo, Yo = R2B.make_batch([maps[old]], [M.PHASES[old]], BATCH // 2, g)
                    L = max(Xc.shape[1], Xo.shape[1])
                    if Xc.shape[1] < L: Xc = F.pad(Xc, (0, L - Xc.shape[1]), value=M.PAD)
                    if Xo.shape[1] < L: Xo = F.pad(Xo, (0, L - Xo.shape[1]), value=M.PAD)
                    X = torch.cat([Xc, Xo], 0).to(device); Y = torch.cat([Yc, Yo], 0).to(device)
                else:
                    X, Y = R2B.make_batch([mapping], [pid], BATCH, g); X = X.to(device); Y = Y.to(device)
                loss = F.cross_entropy(model(X), Y)
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        accs = [R2B.eval_with_token(model, M.PHASES[j], maps[j], device) for j in range(3)]
        hist.append({"phase": pi + 1, "acc_after": accs})
    model.eval(); per = []
    for j, (pid, mapping) in enumerate(zip(M.PHASES, maps)):
        correct = R2B.eval_with_token(model, pid, mapping, device)
        wrong = R2B.eval_with_token(model, M.PHASES[(j + 1) % 3], mapping, device)
        per.append({"phase": j + 1, "correct_phase": correct, "wrong_phase": wrong,
                    "gain": round(correct - wrong, 4)})
    return {"variant": variant, "seed": seed, "maps": maps, "history": hist,
            "final_ABC": [p["correct_phase"] for p in per], "phases": per,
            "mean_gain": round(sum(p["gain"] for p in per) / 3, 4)}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-R3 slow-delta/replay necessity in R2b setup; toy; not architecture proof",
           "pre_registration": "DLMPA-R3-预注册-20261221.md", "device": str(device),
           "steps_per_phase": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS,
           "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        for s in SEEDS:
            r = run(v, s, device); res["runs"][v].append(r)
            print("DONE", v, s, {"ABC": r["final_ABC"], "gain": r["mean_gain"]}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        f = res["runs"]["full"][i]; nr = res["runs"]["no_replay"][i]; fr = res["runs"]["frozen"][i]; au = res["runs"]["all_update_replay"][i]
        fA, fB, fC = f["final_ABC"]; nA, nB, nC = nr["final_ABC"]; zA, zB, zC = fr["final_ABC"]; aA, aB, aC = au["final_ABC"]
        ok = bool(fA >= .75 and fB >= .75 and fC >= .75 and min(nA, nB) <= .50 and min(zB, zC) <= .50)
        rows.append({"seed": s, "full_ABC": [fA, fB, fC], "no_replay_ABC": [nA, nB, nC],
                     "frozen_ABC": [zA, zB, zC], "all_update_replay_ABC": [aA, aB, aC],
                     "full_gain": f["mean_gain"], "passed_seed": ok})
    res["gate_rows"] = rows; res["passed_prereg"] = bool(all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
