# -*- coding: utf-8 -*-
"""DLMPA-R2b: phase token appended at readout position; same block/slow-delta/replay.
Pre-registered: DLMPA-R2b-预注册-20261221.md. Toy; not full architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min2 as M

OUT = os.path.join(HERE, "dlmpa_r2b_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, BATCH, LR = 150, 16, 1e-3


def make_batch(phase_map, phase_ids, n, gen):
    xs, ys = [], []
    for _ in range(n):
        k = int(torch.randint(0, len(M.P), (1,), generator=gen))
        ph = int(torch.randint(0, len(phase_ids), (1,), generator=gen))
        xs.append(M.P[k] + [phase_ids[ph]]); ys.append(M.LB + phase_map[ph][k])
    L = max(len(a) for a in xs)
    X = torch.full((n, L), M.PAD, dtype=torch.long)
    for i, a in enumerate(xs): X[i, :len(a)] = torch.tensor(a)
    return X, torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def eval_with_token(model, token, mapping, device, n_per_key=16):
    ok = 0
    for k in range(4):
        x = torch.tensor([M.P[k] + [token]], dtype=torch.long, device=device)
        pred = int(model(x)[0].argmax())
        ok += int(pred == M.LB + mapping[k]) * n_per_key
    return round(ok / (4 * n_per_key), 4)


def run(seed, device):
    torch.manual_seed(seed)
    model = M.DLMPA2Model().to(device); M.freeze_base(model); model.train()
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad], lr=LR)
    g = torch.Generator().manual_seed(seed + 7)
    maps = [torch.randperm(4, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    for pi, (pid, mapping) in enumerate(zip(M.PHASES, maps)):
        model.train()
        for step in range(STEPS):
            if pi > 0:
                Xc, Yc = make_batch([mapping], [pid], BATCH // 2, g)
                old = torch.randint(0, pi, (1,), generator=g).item()
                Xo, Yo = make_batch([maps[old]], [M.PHASES[old]], BATCH // 2, g)
                L = max(Xc.shape[1], Xo.shape[1])
                if Xc.shape[1] < L: Xc = F.pad(Xc, (0, L - Xc.shape[1]), value=M.PAD)
                if Xo.shape[1] < L: Xo = F.pad(Xo, (0, L - Xo.shape[1]), value=M.PAD)
                X = torch.cat([Xc, Xo], 0).to(device); Y = torch.cat([Yc, Yo], 0).to(device)
            else:
                X, Y = make_batch([mapping], [pid], BATCH, g); X = X.to(device); Y = Y.to(device)
            loss = F.cross_entropy(model(X), Y)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); per = []
    for j, (pid, mapping) in enumerate(zip(M.PHASES, maps)):
        correct = eval_with_token(model, pid, mapping, device)
        wrong = eval_with_token(model, M.PHASES[(j + 1) % 3], mapping, device)
        per.append({"phase": j + 1, "mapping": mapping, "correct_phase": correct, "wrong_phase": wrong,
                    "gain": round(correct - wrong, 4)})
    mean_gain = round(sum(p["gain"] for p in per) / 3, 4)
    return {"seed": seed, "phases": per, "mean_gain": mean_gain,
            "abc_correct": [p["correct_phase"] for p in per],
            "passed_diag": bool(mean_gain >= 0.30)}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-R2b phase-at-readout diagnostic; toy; not architecture proof",
           "pre_registration": "DLMPA-R2b-预注册-20261221.md", "device": str(device), "runs": []}
    for s in SEEDS:
        r = run(s, device); res["runs"].append(r)
        print("DONE", s, {"mean_gain": r["mean_gain"], "ABC": r["abc_correct"]}, flush=True)
    res["passed_prereg"] = bool(all(r["passed_diag"] for r in res["runs"]))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"runs": res["runs"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
