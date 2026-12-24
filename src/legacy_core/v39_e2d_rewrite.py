# -*- coding: utf-8 -*-
"""E2d：teacher-feedback 错误驱动重写最小机制（非无教师自纠）。"""
import json, os, sys
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v36_write_head import TinyGPTWrite, write_seq, read_seq, load_data, LABEL0, TEXT, CLS

OUT = os.path.join(HERE, "v39_e2d_results.json")
NEED = 254; NO = 255; REWRITE = 249


def key_seq(ids, typ): return list(ids) + [CLS], [typ] * len(ids) + [TEXT]
def cue_seq(ids, typ, cue): return list(ids) + [cue], [typ] * len(ids) + [TEXT]
def rewrite_seq(ids, typ, wrong, true): return list(ids) + [wrong, REWRITE, true], [typ] * len(ids) + [TEXT, TEXT, TEXT]


def batch(rows, kind, cue=None):
    xs, ts, ys = [], [], []
    for ids, typ, lab in rows:
        if kind == "key": a, b = key_seq(ids, typ); y = LABEL0 + lab
        elif kind == "read": a, b = read_seq(LABEL0 + lab); b = [TEXT] * len(a); y = LABEL0 + lab
        elif kind == "rewrite":
            a, b = rewrite_seq(ids, typ, LABEL0 + (lab + 1) % 6, LABEL0 + lab); y = LABEL0 + lab
        else:
            a, b = cue_seq(ids, typ, cue); y = LABEL0 + lab if cue == NEED else NO
        xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs); X = torch.full((len(rows), L), 252, dtype=torch.long); T = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys)


def train(seed):
    torch.manual_seed(seed); tr, te = load_data()
    trs = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in tr[mode]]
    tes = [(ids, typ, lab) for mode in ("image", "audio") for ids, typ, lab in te[mode]]
    m = TinyGPTWrite(); opt = torch.optim.Adam(m.parameters(), lr=0.001); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(800):
        rows = [trs[int(torch.randint(0, len(trs), (1,), generator=g))] for _ in range(32)]
        Xk, Tk, Y = batch(rows, "key"); Xr, Tr, Yr = batch(rows, "read")
        loss = F.cross_entropy(m(Xk, Tk)[:, -1, :], Y) + F.cross_entropy(m(Xr, Tr)[:, -1, :], Yr)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    for p in m.parameters(): p.requires_grad = False
    for p in m.write_head.parameters(): p.requires_grad = True
    opt2 = torch.optim.Adam(m.write_head.parameters(), lr=0.001); g2 = torch.Generator().manual_seed(seed + 2)
    for _ in range(800):
        rows = [trs[int(torch.randint(0, len(trs), (1,), generator=g2))] for _ in range(32)]
        for kind, cue in (("write", NEED), ("write", NO), ("rewrite", None)):
            if kind == "write": Xw, Tw, Yw = batch(rows[:16], "write", cue)
            else: Xw, Tw, Yw = batch(rows[:16], "rewrite")
            loss = F.cross_entropy(m.write_logits(Xw, Tw), Yw)
            opt2.zero_grad(); loss.backward(); opt2.step()
    m.eval(); init_ok = 0; wrong = 0; rewrite_ok = 0; no_rewrite_ok = 0; n = len(tes)
    with torch.no_grad():
        for ids, typ, lab in tes:
            y = LABEL0 + lab
            a, b = cue_seq(ids, typ, NEED); pred = int(m.write_logits(torch.tensor([a]), torch.tensor([b])).argmax())
            c, d = read_seq(pred); got = int(m(torch.tensor([c]), torch.tensor([d]))[0, len(c) - 1, :].argmax())
            init_ok += int(got == y); no_rewrite_ok += int(got == y)
            if got != y:
                wrong += 1
                # 纠正反馈：给 true label token + REWRITE；由模型写修正后的 memory token
                a2, b2 = rewrite_seq(ids, typ, pred, y); corr = int(m.write_logits(torch.tensor([a2]), torch.tensor([b2])).argmax())
                c2, d2 = read_seq(corr); got2 = int(m(torch.tensor([c2]), torch.tensor([d2]))[0, len(c2) - 1, :].argmax())
                rewrite_ok += int(got2 == y)
    return {"initial_acc": round(init_ok / n, 3), "wrong": wrong, "rewrite_fixed": rewrite_ok,
            "rewrite_wrong_rate": round((wrong - rewrite_ok) / max(1, wrong), 3),
            "no_rewrite_wrong_rate": round((n - no_rewrite_ok) / max(1, n), 3)}


def main():
    res = {"note": "E2d teacher-feedback rewrite minimal; not autonomous self-correction; not AGI", "seeds": []}
    for s in (0, 1, 2):
        r = train(s); res["seeds"].append(r); print(s, r, flush=True)
    res["mean"] = {k: round(sum(r[k] for r in res["seeds"]) / 3, 3) for k in ("initial_acc", "rewrite_wrong_rate", "no_rewrite_wrong_rate")}
    # 判据按总 wrong/总 fixed（3 seeds 合并）算
    w = sum(r["wrong"] for r in res["seeds"]); f = sum(r["rewrite_fixed"] for r in res["seeds"])
    post = (w - f) / max(1, w); pre = res["mean"]["no_rewrite_wrong_rate"]
    res["pooled_rewrite_wrong_rate"] = round(post, 3); res["pooled_wrong"] = w
    res["passed_prereg"] = bool(post <= 0.10 and pre >= 0.90)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"mean": res["mean"], "pooled_wrong": w, "pooled_post_wrong": post, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
