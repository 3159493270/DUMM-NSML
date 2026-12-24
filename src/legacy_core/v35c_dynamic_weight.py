# -*- coding: utf-8 -*-
"""E1c：动态权重（加阶段 token，修复 E1/E1b 的不可辨识目标）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v35_dynamic_weight import TinyGPT, load_data, MAPS, whash

OUT = os.path.join(HERE, "v35c_dynamic_weight_results.json")
CLS = 253; PHASE_TOK = {"A": 246, "B": 247, "C": 248}; TEXT, IMG, AUD = 1, 2, 3


def seq_for(ids, typ, phase):
    return [PHASE_TOK[phase]] + list(ids) + [CLS], [TEXT] + [typ] * len(ids) + [TEXT]


def make_batch(trains, n, gen, phase):
    xs, ts, ys = [], [], []
    for _ in range(n):
        mode = "image" if int(torch.randint(0, 2, (1,), generator=gen)) == 0 else "audio"
        ids, typ, lab = trains[mode][int(torch.randint(0, len(trains[mode]), (1,), generator=gen))]
        a, b = seq_for(ids, typ, phase); xs.append(a); ts.append(b); ys.append(MAPS[phase][lab])
    L = max(len(x) for x in xs); X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])


def eval_acc(m, tests, phase):
    m.eval(); ok = n = 0
    with torch.no_grad():
        for mode in ("image", "audio"):
            for ids, typ, lab in tests[mode]:
                a, b = seq_for(ids, typ, phase)
                x = torch.tensor([a + [252] * (16 - len(a))]); t = torch.tensor([b + [0] * (16 - len(b))])
                ok += int(int(m(x, t)[0, len(a) - 1, :].argmax()) == MAPS[phase][lab]); n += 1
    return ok / max(1, n)


def run(mode, seed):
    torch.manual_seed(seed); trains, tests = load_data()
    use_lora = mode != "full_update_replay"
    m = TinyGPT(use_lora=use_lora)
    if use_lora:
        for p in m.parameters(): p.requires_grad = False
        params = m.lora_params()
        for p in params: p.requires_grad = True
    else:
        params = list(m.parameters())
    opt = torch.optim.Adam(params, lr=0.001); g = torch.Generator().manual_seed(seed + 10); rg = torch.Generator().manual_seed(seed + 20)
    hashes = []
    for pi, phase in enumerate(("A", "B", "C")):
        if mode == "frozen" and pi > 0:
            pass
        else:
            for _ in range(800):
                X, T, Y, pos = make_batch(trains, 32, g, phase)
                loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
                if mode in ("lora_replay", "full_update_replay") and pi > 0:
                    for prev in ("A", "B", "C")[:pi]:
                        Xr, Tr, Yr, pr = make_batch(trains, 32, rg, prev)
                        loss = loss + F.cross_entropy(m(Xr, Tr)[torch.arange(len(Xr)), pr], Yr)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hashes.append(whash(params))
    return {ph: round(eval_acc(m, tests, ph), 3) for ph in ("A", "B", "C")}, hashes


def main():
    res = {"note": "E1c dynamic weights LoRA replay with phase token; not AGI", "runs": {}}
    for mode in ("lora_replay", "lora_no_replay", "frozen", "full_update_replay"):
        rs = [run(mode, s) for s in (0, 1, 2)]
        means = {ph: round(sum(x[0][ph] for x in rs) / 3, 3) for ph in ("A", "B", "C")}
        res["runs"][mode] = {"seeds": [x[0] for x in rs], "mean": means, "hashes": [x[1] for x in rs]}
        print(mode, means, flush=True)
    fr = res["runs"]["lora_replay"]["mean"]
    passed = fr["A"] >= 0.75 and fr["B"] >= 0.75 and fr["C"] >= 0.75
    nr = res["runs"]["lora_no_replay"]["mean"]; fz = res["runs"]["frozen"]["mean"]
    passed = passed and (min(nr.values()) <= 0.50 or min(fz.values()) <= 0.50)
    res["passed_prereg"] = bool(passed)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
