# -*- coding: utf-8 -*-
"""E5k：软匹配 pointer + 训练期位置辅助，推理硬 argmax 指针。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v66_e5j_supervised_pointer import SoftMatchPointer, make_ep
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v67_e5k_results.json")
MLEN, QLEN = 32, 16


def run(variant, seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
    starts = list(range(0, split - MLEN, 8)); vstarts = list(range(split, len(arr) - MLEN, 64))
    m = SoftMatchPointer(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(1000):
        xs, ys, ps = [], [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y, p = make_ep(arr, s, "full", g); xs.append(a); ys.append(y); ps.append(p)
        logits, att = m(torch.tensor(xs))
        loss = F.cross_entropy(logits, torch.tensor(ys)) + 5.0 * F.cross_entropy(torch.log(att.clamp_min(1e-8)), torch.tensor(ps))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, y, p = make_ep(arr, s, variant, tg)
            logits, att = m(torch.tensor([a]))
            phat = int(att[0].argmax())
            mem = a[1:1 + MLEN]
            pred = int(mem[phat + QLEN])
            ok += int(pred == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5k hard-argmax pointer readout, soft-match + training-only location aux; not AGI", "runs": {}}
    for variant in ("full", "corrupt"):
        accs = [round(run(variant, s), 3) for s in (0, 1, 2)]
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
