# -*- coding: utf-8 -*-
"""E2k：更多 on-policy 错误样本 + 更长 rewrite 训练（seeds 6/7/8）。"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v58_e2j_integrated import UnifiedWriteGPT2, protos, batch, rewrite_batch, NOWRITE, ERR
from v36_write_head import load_data

OUT = os.path.join(HERE, "v58c_e2k_results.json")


def train(seed):
    torch.manual_seed(seed); P = protos(); m = UnifiedWriteGPT2(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(1200):
        X, T, Y, isnew, _ = batch(P, 32, g)
        loss = F.cross_entropy(m.write_logits(X, T), Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    for p in m.parameters(): p.requires_grad = False
    gt = torch.Generator().manual_seed(seed + 2); tr_rows = []
    with torch.no_grad():
        for _ in range(1000):
            X, T, Y, isnew, rows = batch(P, 16, gt)
            pred = m.write_logits(X, T).argmax(-1)
            for i, r in enumerate(rows):
                if r[3] and int(pred[i]) != int(Y[i]): tr_rows.append((r, int(pred[i])))
    for p in m.rewrite_head.parameters(): p.requires_grad = True
    opt2 = torch.optim.Adam(m.rewrite_head.parameters(), lr=0.001); g2 = torch.Generator().manual_seed(seed + 3)
    if tr_rows:
        for _ in range(1500):
            rs = [tr_rows[int(torch.randint(0, len(tr_rows), (1,), generator=g2))] for _ in range(min(32, len(tr_rows)))]
            X, T, Y = rewrite_batch([r[0] for r in rs], [r[1] for r in rs])
            loss = F.cross_entropy(m.rewrite_logits(X, T), Y)
            opt2.zero_grad(); loss.backward(); opt2.step()
    m.eval(); tg = torch.Generator().manual_seed(999)
    X, T, Y, isnew, rows = batch(P, 256, tg)
    with torch.no_grad():
        pred = m.write_logits(X, T).argmax(-1)
        gate = float((((~isnew) & (pred == NOWRITE)) | (isnew & (pred != NOWRITE))).float().mean())
        new_idx = isnew.nonzero(as_tuple=True)[0]
        init_ok = float((pred[new_idx] == Y[new_idx]).float().mean())
        wrong_idx = [int(i) for i in new_idx if int(pred[i]) != int(Y[i])]
        fixed = 0
        for i in wrong_idx:
            xr, trr, yr = rewrite_batch([rows[i]], [int(pred[i])])
            fixed += int(int(m.rewrite_logits(xr, trr).argmax()) == int(Y[i]))
    return {"gate": round(gate, 3), "new_init": round(init_ok, 3), "new_wrong": len(wrong_idx),
            "rewrite_fixed": fixed, "post_wrong_rate": round((len(wrong_idx) - fixed) / max(1, len(wrong_idx)), 3),
            "onpolicy_rows": len(tr_rows)}


def main():
    res = {"note": "E2k more on-policy + longer rewrite; seeds 6/7/8; not AGI", "seeds": []}
    for s in (6, 7, 8):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in ("gate", "new_init", "post_wrong_rate")}
    w = sum(r["new_wrong"] for r in res["seeds"]); f = sum(r["rewrite_fixed"] for r in res["seeds"])
    res["pooled_wrong"] = w; res["pooled_fixed"] = f; res["pooled_post_wrong"] = round((w - f) / max(1, w), 3)
    res["passed_prereg"] = bool(res["mean"]["gate"] >= 0.85 and res["mean"]["new_init"] >= 0.75 and res["pooled_post_wrong"] <= 0.60)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "pooled": [w, f, res["pooled_post_wrong"]], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
