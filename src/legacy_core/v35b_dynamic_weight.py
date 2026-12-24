# -*- coding: utf-8 -*-
"""E1b：E1 的步数/回放量加强版（新预注册；不改 E1 判据）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v35_dynamic_weight import TinyGPT, load_data, make_batch, eval_acc, whash

OUT = os.path.join(HERE, "v35b_dynamic_weight_results.json")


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
    opt = torch.optim.Adam(params, lr=0.001)
    g = torch.Generator().manual_seed(seed + 10); rg = torch.Generator().manual_seed(seed + 20)
    hashes = []
    for pi, phase in enumerate(("A", "B", "C")):
        if mode == "frozen" and pi > 0:
            pass
        else:
            for _ in range(1000):
                X, T, Y, pos = make_batch(trains, 32, g, phase)
                loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
                if mode in ("lora_replay", "full_update_replay") and pi > 0:
                    for prev in ("A", "B", "C")[:pi]:
                        Xr, Tr, Yr, pr = make_batch(trains, 32, rg, prev)
                        loss = loss + F.cross_entropy(m(Xr, Tr)[torch.arange(len(Xr)), pr], Yr)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hashes.append(whash(params))
    out = {ph: round(eval_acc(m, tests, ph), 3) for ph in ("A", "B", "C")}
    return out, hashes


def main():
    res = {"note": "E1b dynamic weights LoRA replay (1000 steps, 32 replay/prev); not AGI", "runs": {}}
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
