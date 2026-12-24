# -*- coding: utf-8 -*-
"""刀一修：写闭环干净对照（答题时把原事实替换为 PAD，只让答案从写块读）。"""
import json, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT

OUT = os.path.join(HERE, "asst_gate_write_clean_results.json")
IN_, WSTART, QUERY = 250, 253, 251
MW, MK, MV, MQ = 4, 5, 6, 7
K0, V0 = 176, 200; NP = 4
STEPS = 3000; BATCH = 32; LR = 1e-3; SEEDS = [3, 4, 5]
PAD = 252


def make_ep(g):
    keys = torch.randperm(9, generator=g)[:NP].tolist()
    vals = torch.randperm(9, generator=g)[:NP].tolist()
    q = int(torch.randint(0, NP, (1,), generator=g))
    ids = [IN_]; ty = [MW]
    for i in range(NP):
        ids += [K0 + keys[i], V0 + vals[i]]; ty += [MK, MV]
    ids.append(WSTART); ty.append(MW); wpos = len(ids) - 1
    for i in range(NP):
        ids.append(K0 + keys[i]); ty.append(MK)
        ids.append(V0 + vals[i]); ty.append(MV)
    wend = len(ids) - 1
    ids.append(QUERY); ty.append(MQ)
    ids.append(K0 + keys[q]); ty.append(MQ)
    apos = len(ids) - 1
    ids.append(V0 + vals[q]); ty.append(MV)
    return ids, ty, wpos, wend, apos, keys, vals, q


def batch(gen, n):
    eps = [make_ep(gen) for _ in range(n)]
    L = max(len(e[0]) for e in eps)
    X = torch.full((n, L), PAD, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    Xc = torch.full((n, L), PAD, dtype=torch.long); Tc = torch.zeros((n, L), dtype=torch.long)
    Y = torch.full((n, L), PAD, dtype=torch.long); meta = []
    for i, (ids, ty, wpos, wend, apos, keys, vals, q) in enumerate(eps):
        X[i, :len(ids)] = torch.tensor(ids); T[i, :len(ty)] = torch.tensor(ty)
        Xc[i, :len(ids)] = torch.tensor(ids); Tc[i, :len(ty)] = torch.tensor(ty)
        Xc[i, :wpos] = PAD; Tc[i, :wpos] = 1            # 答题时隐去原事实
        for j in range(1, len(ids)): Y[i, j-1] = ids[j]
        meta.append((wpos, wend, apos))
    return X, T, Xc, Tc, Y, meta


def run(seed):
    torch.manual_seed(seed); m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time()
    for step in range(STEPS):
        X, T, Xc, Tc, Y, meta = batch(g, BATCH)
        logits = m(X, T); logits_c = m(Xc, Tc)
        ls = []
        for i, (wpos, wend, apos) in enumerate(meta):
            for p in range(wpos, wend):
                ls.append(F.cross_entropy(logits[i, p], Y[i, p]))
            ls.append(F.cross_entropy(logits_c[i, apos], Y[i, apos]))
        loss = torch.stack(ls).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            print("seed", seed, "step", step, "loss", round(float(loss), 4), round(time.time()-t0, 1), flush=True)
    m.eval(); g = torch.Generator().manual_seed(999); n = 256
    ok_w = ok_a = ok_cf = ok_ct = 0
    with torch.no_grad():
        for _ in range(n):
            ids, ty, wpos, wend, apos, keys, vals, q = make_ep(g)
            prefix = ids[:wpos+1]; pty = ty[:wpos+1]
            gen = []
            for k in range(2 * NP):
                x = torch.tensor([prefix + gen])
                tvec = pty + [MK if j % 2 == 0 else MV for j in range(len(gen))]
                nxt = int(m(x, torch.tensor([tvec]))[0, -1].argmax()); gen.append(nxt)
            target = ids[wpos+1:wend+1]; ok_w += int(gen == target)
            xfull = prefix + gen + [QUERY, K0 + keys[q]]
            tfull = pty + [MK if j % 2 == 0 else MV for j in range(len(gen))] + [MQ, MQ]
            xc = list(xfull); tc = list(tfull)
            for j in range(wpos): xc[j] = PAD; tc[j] = 1
            pred = int(m(torch.tensor([xc]), torch.tensor([tc]))[0, -1].argmax())
            ok_a += int(pred == V0 + vals[q])
            cvals = torch.randperm(9, generator=g)[:NP].tolist()
            if cvals == vals: cvals = cvals[1:] + cvals[:1]
            wblock = []
            for i in range(NP): wblock += [K0 + keys[i], V0 + cvals[i]]
            xcc = prefix + wblock + [QUERY, K0 + keys[q]]
            tcc = pty + [MK, MV] * NP + [MQ, MQ]
            for j in range(wpos): xcc[j] = PAD; tcc[j] = 1
            pred2 = int(m(torch.tensor([xcc]), torch.tensor([tcc]))[0, -1].argmax())
            ok_cf += int(pred2 == V0 + cvals[q]); ok_ct += int(pred2 == V0 + vals[q])
    return {"seed": seed, "write_acc": round(ok_w/n, 3), "answer_acc_clean": round(ok_a/n, 3),
            "corrupt_write_follow_clean": round(ok_cf/n, 3), "corrupt_write_true_clean": round(ok_ct/n, 3),
            "elapsed_s": round(time.time()-t0, 1)}


def main():
    res = {"note": "gate cut 1 clean control: facts hidden at answer time; toy; NOT AGI/LLM", "runs": []}
    for s in SEEDS:
        r = run(s); res["runs"].append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    for k in ("write_acc", "answer_acc_clean", "corrupt_write_follow_clean"):
        res["min_" + k] = round(min(r[k] for r in res["runs"]), 3)
        res["mean_" + k] = round(sum(r[k] for r in res["runs"]) / 3, 3)
    res["passed_prereg"] = bool(
        res["min_write_acc"] >= 0.80 and res["min_answer_acc_clean"] >= 0.80 and res["min_corrupt_write_follow_clean"] >= 0.80)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ("min_write_acc", "min_answer_acc_clean", "min_corrupt_write_follow_clean", "passed_prereg")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
