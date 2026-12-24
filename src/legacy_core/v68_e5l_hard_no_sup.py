# -*- coding: utf-8 -*-
"""E5l：无位置监督训练 soft-match pointer + 推理硬 argmax 指针。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v66_e5j_supervised_pointer import SoftMatchPointer, make_ep
from v60_l1_text_memory_random import load_arr

OUT = os.path.join(HERE, "v68_e5l_results.json")
MLEN, QLEN = 32, 16


def run(variant, seed):
    torch.manual_seed(seed); arr = load_arr(); split = int(len(arr) * 0.8)
    starts = list(range(0, split - MLEN, 8)); vstarts = list(range(split, len(arr) - MLEN, 64))
    m = SoftMatchPointer(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(2000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y, p = make_ep(arr, s, "full", g); xs.append(a); ys.append(y)
        logits, att = m(torch.tensor(xs))
        loss = F.cross_entropy(logits, torch.tensor(ys))  # 无位置监督
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999); ok = n = 0; att_correct = 0
    with torch.no_grad():
        for _ in range(256):
            s = vstarts[int(torch.randint(0, len(vstarts), (1,), generator=tg))]
            a, y, p = make_ep(arr, s, variant, tg)
            logits, att = m(torch.tensor([a])); phat = int(att[0].argmax())
            mem = a[1:1 + MLEN]; pred = int(mem[phat + QLEN])
            ok += int(pred == int(y)); n += 1
    return ok / n, att_correct


def main():
    res = {"note": "E5l hard pointer readout, NO location supervision in training; not AGI", "runs": {}}
    for variant in ("full", "corrupt"):
        accs = []
        for s in (0, 1, 2): accs.append(round(run(variant, s)[0], 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    f = res["runs"]["full"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(f >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
