# -*- coding: utf-8 -*-
"""刀一：写闭环（write loop）— 让 108k toy 自己吐 memory token 再读它。
任务：给 4 对 键→值（单 token），模型要先“写”出 8 个记忆 token（copy），再[QUERY]某个键→答值。
对照：写错（把写进去的值换掉）→ 看它答“写的那个”还是“原来给的那个”。
判据（预注册）：full 答对 ≥0.80，写对 ≥0.80；写错对照里 ≥0.80 跟“写的那个”走。
输出：asst_gate_write_results.json
"""
import json, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT

OUT = os.path.join(HERE, "asst_gate_write_results.json")
IN_, WSTART, QUERY = 250, 253, 251
MW, MK, MV, MQ = 4, 5, 6, 7
K0, V0 = 176, 200
NP = 4
STEPS = 3000; BATCH = 32; LR = 1e-3; SEEDS = [3, 4, 5]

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
    X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    Y = torch.full((n, L), 252, dtype=torch.long); P = []
    for i, (ids, ty, wpos, wend, apos, keys, vals, q) in enumerate(eps):
        X[i, :len(ids)] = torch.tensor(ids); T[i, :len(ty)] = torch.tensor(ty)
        for j in range(1, len(ids)): Y[i, j-1] = ids[j]
        ps = list(range(wpos, wend)) + [apos]
        P.append(ps)
    return X, T, Y, P

def run(seed):
    torch.manual_seed(seed)
    m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time()
    for step in range(STEPS):
        X, T, Y, P = batch(g, BATCH)
        logits = m(X, T)
        ls = [F.cross_entropy(logits[i, p], Y[i, p]) for i in range(len(X)) for p in P[i]]
        loss = torch.stack(ls).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 1000 == 0:
            print("seed", seed, "step", step, "loss", round(float(loss), 4), round(time.time()-t0, 1), flush=True)
    # eval
    m.eval(); g = torch.Generator().manual_seed(999); n = 256
    ok_w = ok_a = ok_c_follow = ok_c_true = 0
    with torch.no_grad():
        for _ in range(n):
            ids, ty, wpos, wend, apos, keys, vals, q = make_ep(g)
            prefix = ids[:wpos+1]; pty = ty[:wpos+1]
            # free-run write: generate 2*NP tokens
            gen = []
            for _k in range(2 * NP):
                x = torch.tensor([prefix + gen]); t = torch.tensor([pty + [MK if _k % 2 == 0 else MV] * len(gen)])
                # types for generated tokens: fix as expected pattern
                tvec = pty + [MK if j % 2 == 0 else MV for j in range(len(gen))]
                nxt = int(m(x, torch.tensor([tvec]))[0, -1].argmax())
                gen.append(nxt)
            target = ids[wpos+1:wend+1]
            ok_w += int(gen == target)
            x = torch.tensor([prefix + gen + [QUERY, K0 + keys[q]]])
            t = torch.tensor([pty + [MK if j % 2 == 0 else MV for j in range(len(gen))] + [MQ, MQ]])
            pred = int(m(x, t)[0, -1].argmax())
            ok_a += int(pred == V0 + vals[q])
            # corrupt write control: rewrite the write block with a permuted value assignment
            cvals = torch.randperm(9, generator=g)[:NP].tolist()
            if cvals == vals: cvals = cvals[1:] + cvals[:1]
            wblock = []
            for i in range(NP): wblock += [K0 + keys[i], V0 + cvals[i]]
            x = torch.tensor([prefix + wblock + [QUERY, K0 + keys[q]]])
            t = torch.tensor([pty + [MK, MV] * NP + [MQ, MQ]])
            pred = int(m(x, t)[0, -1].argmax())
            ok_c_follow += int(pred == V0 + cvals[q]); ok_c_true += int(pred == V0 + vals[q])
    return {"seed": seed, "write_acc": round(ok_w/n, 3), "answer_acc": round(ok_a/n, 3),
            "corrupt_write_follow": round(ok_c_follow/n, 3), "corrupt_write_true": round(ok_c_true/n, 3),
            "elapsed_s": round(time.time()-t0, 1)}

def main():
    res = {"note": "gate cut 1: write loop toy (self-generated memory tokens then read); NOT AGI/LLM", "runs": []}
    for s in SEEDS:
        r = run(s); res["runs"].append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    w = [r["write_acc"] for r in res["runs"]]; a = [r["answer_acc"] for r in res["runs"]]
    cf = [r["corrupt_write_follow"] for r in res["runs"]]
    res["mean_write_acc"] = round(sum(w)/3, 3); res["mean_answer_acc"] = round(sum(a)/3, 3)
    res["mean_corrupt_follow"] = round(sum(cf)/3, 3)
    res["passed_prereg"] = bool(min(w) >= 0.80 and min(a) >= 0.80 and min(cf) >= 0.80)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ("mean_write_acc", "mean_answer_acc", "mean_corrupt_follow", "passed_prereg")}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
