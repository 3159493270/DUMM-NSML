# -*- coding: utf-8 -*-
"""DLMPA-R30: three modalities (image/audio/text class-name tokens) + all-update baseline,
slow-loop A/B/C query-only with phase at readout; no fast ΔW.
Pre-registered: DLMPA-R30-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_min2 as M
import dlmpa_r10_context as R10

OUT = os.path.join(HERE, "dlmpa_r30_results.json")
SEEDS = [20261221, 20261222, 20261223]
VARIANTS = ["slow_full", "slow_no_replay", "frozen", "all_update_replay"]
STEPS, BATCH, LR = 1000, 16, 1e-3
PHASES = [260, 261, 262]; LB = 240; TEXT_MOD = 302; PAD = 252
NAMES = ["checker", "horizontal", "vertical", "high", "middle", "low"]


def text_tokens(name, length=16):
    # 字符级类名 token（150..213），pad 到 16
    ids = [150 + (ord(c) % 64) for c in name][:length]
    return ids + [PAD] * (length - len(ids))


# per class items: image classes 0-2, audio 3-5, plus text name item for every class
TRAIN = {c: [] for c in range(6)}; TEST = {c: [] for c in range(6)}
for c in range(6):
    for mod, toks in R10.TRAIN[c]:
        TRAIN[c].append((mod, list(toks)[:16] + [PAD] * max(0, 16 - len(toks))))
    for mod, toks in R10.TEST[c]:
        TEST[c].append((mod, list(toks)[:16] + [PAD] * max(0, 16 - len(toks))))
    TRAIN[c].append((TEXT_MOD, text_tokens(NAMES[c])))
    TEST[c].append((TEXT_MOD, text_tokens(NAMES[c])))


def make_batch(phase_map, phase_ids, n, gen):
    xs, ys = [], []
    for _ in range(n):
        cls = int(torch.randint(0, 6, (1,), generator=gen))
        mod, toks = TRAIN[cls][int(torch.randint(0, len(TRAIN[cls]), (1,), generator=gen))]
        ph = int(torch.randint(0, len(phase_ids), (1,), generator=gen))
        xs.append([mod] + toks + [phase_ids[ph]])
        ys.append(LB + phase_map[ph][cls])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def eval_phase(m, phase_id, mapping, device, n_per_item=8):
    m.eval(); ok = 0; total = 0
    for cls in range(6):
        for mod, toks in TEST[cls]:
            for _ in range(n_per_item):
                x = torch.tensor([[mod] + toks + [phase_id]], dtype=torch.long, device=device)
                pred = int(m(x)[0].argmax())
                ok += int(pred == LB + mapping[cls]); total += 1
    return round(ok / total, 4)


def run(variant, seed, device):
    torch.manual_seed(seed)
    m = M.DLMPA2Model().to(device)
    if variant == "all_update_replay":
        for p in m.parameters(): p.requires_grad = True
        opt = torch.optim.Adam(m.parameters(), lr=LR)
    elif variant == "frozen":
        M.freeze_base(m); opt = None
    else:
        M.freeze_base(m)
        opt = torch.optim.Adam([p for n, p in m.named_parameters() if "slow" in n], lr=LR)
    maps = [torch.randperm(6, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    hist = []
    for pi, (pid, mapping) in enumerate(zip(PHASES, maps)):
        if variant != "frozen":
            m.train()
            for step in range(STEPS):
                replay = variant in ("slow_full", "all_update_replay") and pi > 0
                if replay:
                    Xc, Yc = make_batch([mapping], [pid], BATCH // 2, torch.Generator().manual_seed(seed + 1000 + pi * 100000 + step))
                    old = torch.randint(0, pi, (1,), generator=torch.Generator().manual_seed(seed + 2000 + step)).item()
                    Xo, Yo = make_batch([maps[old]], [PHASES[old]], BATCH // 2, torch.Generator().manual_seed(seed + 3000 + step))
                    X = torch.cat([Xc, Xo], 0).to(device); Y = torch.cat([Yc, Yo], 0).to(device)
                else:
                    X, Y = make_batch([mapping], [pid], BATCH, torch.Generator().manual_seed(seed + 4000 + pi * 100000 + step))
                    X = X.to(device); Y = Y.to(device)
                loss = F.cross_entropy(m(X), Y)
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        hist.append({"phase": pi + 1, "acc_after": [eval_phase(m, PHASES[j], maps[j], device) for j in range(3)]})
    final = [eval_phase(m, PHASES[j], maps[j], device) for j in range(3)]
    return {"variant": variant, "seed": seed, "maps": maps, "history": hist, "final_ABC": final}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-R30 three-modality (image/audio/text class-name) slow-loop A/B/C + all-update baseline; fast ΔW removed; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R30-预注册-20261221.md", "device": str(device),
           "steps_per_phase": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS,
           "runs": {v: [] for v in VARIANTS}}
    for v in VARIANTS:
        for s in SEEDS:
            r = run(v, s, device); res["runs"][v].append(r)
            print("DONE", v, s, {"final_ABC": r["final_ABC"]}, flush=True)
    rows = []
    for i, s in enumerate(SEEDS):
        f = res["runs"]["slow_full"][i]; nr = res["runs"]["slow_no_replay"][i]; fr = res["runs"]["frozen"][i]; au = res["runs"]["all_update_replay"][i]
        fA, fB, fC = f["final_ABC"]; nA, nB, nC = nr["final_ABC"]; zA, zB, zC = fr["final_ABC"]; aA, aB, aC = au["final_ABC"]
        ok = bool(fA >= .75 and fB >= .75 and fC >= .75 and min(nA, nB) <= .50 and min(zB, zC) <= .50 and aA >= .75 and aB >= .75 and aC >= .75)
        rows.append({"seed": s, "slow_full_ABC": [fA, fB, fC], "slow_no_replay_ABC": [nA, nB, nC],
                     "frozen_ABC": [zA, zB, zC], "all_update_replay_ABC": [aA, aB, aC], "passed_seed": ok})
    res["gate_rows"] = rows; res["passed_prereg"] = bool(all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
