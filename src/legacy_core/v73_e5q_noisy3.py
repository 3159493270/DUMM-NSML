# -*- coding: utf-8 -*-
"""E5q：含 3 字符噪声 query 的记忆检索（64 字符 memory，硬指针）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v72_e5p_noisy2 import SoftMatchPointer64, make_ep as _make_ep, train, ev, MEM, QUERY, MLEN, QLEN, V, D

OUT = os.path.join(HERE, "v73_e5q_results.json")


def make_ep(arr, s, variant, gen):
    return _make_ep(arr, s, variant, gen, noise=3)


# 重新写 train/ev 以用 noise=3（避免 import 里默认 noise=2）
def train3(seed):
    torch.manual_seed(seed); arr = load_arr() if False else None
    from v60_l1_text_memory_random import load_arr
    arr = load_arr(); split = int(len(arr) * 0.8); starts = list(range(0, split - MLEN, 8))
    m = SoftMatchPointer64(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(2000):
        xs, ys = [], []
        for _ in range(16):
            s = starts[int(torch.randint(0, len(starts), (1,), generator=g))]
            a, y = make_ep(arr, s, "noisy", g); xs.append(a); ys.append(y)
        logits, att = m(torch.tensor(xs)); loss = F.cross_entropy(logits, torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, arr, split


def ev3(m, arr, split, variant, seed=999):
    from v60_l1_text_memory_random import load_arr
    vs = list(range(split, len(arr) - MLEN, 64)); tg = torch.Generator().manual_seed(seed); ok = n = 0
    with torch.no_grad():
        for _ in range(256):
            s = vs[int(torch.randint(0, len(vs), (1,), generator=tg))]
            a, y = make_ep(arr, s, variant, tg); logits, att = m(torch.tensor([a]))
            phat = int(att[0].argmax()); mem = a[1:1 + MLEN]; pred = int(mem[phat + QLEN])
            ok += int(pred == int(y)); n += 1
    return ok / n


def main():
    res = {"note": "E5q 3-char-noise query memory retrieval 64-char hard pointer; not AGI", "runs": {}}
    for variant in ("noisy", "exact", "corrupt"):
        accs = []
        for s in (0, 1, 2):
            m, arr, split = train3(s); accs.append(round(ev3(m, arr, split, variant, 999 + s), 3))
        res["runs"][variant] = {"accs": accs, "mean": round(sum(accs) / 3, 3)}
        print(variant, res["runs"][variant], flush=True)
    n = res["runs"]["noisy"]["mean"]; e = res["runs"]["exact"]["mean"]; c = res["runs"]["corrupt"]["mean"]
    res["passed_prereg"] = bool(n >= 0.70 and e >= 0.80 and c <= 0.30)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
