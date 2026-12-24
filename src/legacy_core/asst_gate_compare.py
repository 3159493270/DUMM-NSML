# -*- coding: utf-8 -*-
"""刀二：闸门对照（同任务、同数据、同步数）
A = 记忆原生 token（带 MW/MK/MV/MQ 类型）—— 用 E3o 已有成绩 seeds 3/4/5（1.000/0.992/1.000）
B = 同样的 token 当“普通上下文”（所有类型都设成 TEXT=1）—— 本脚本新训 3 seeds
C = 无记忆 —— 用 E3q 已有成绩（no_memory 0.112 / corrupt 0.128）
D = 参数化：固定映射学进权重（无记忆序列）—— 本脚本新训 3 seeds
判据：A_mean − B_mean ≥ 0.10 → 记忆原生 token 有优势；否则没赢（照实报）。
输出：asst_gate_compare_results.json
"""
import json, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from v34_minimal_unified_prototype import UnifiedTokenGPT
from v51_e3l_mixed12 import get_protos, make_ep, LB, QUERY, MQ

OUT = os.path.join(HERE, "asst_gate_compare_results.json")
SEEDS = [3, 4, 5]; STEPS = 5000; BATCH = 32; LR = 1e-3

def batch_plain(P, n, gen):
    xs, ts, ys = [], [], []
    for _ in range(n):
        a, b, y = make_ep(P, gen, "full")
        b = [1] * len(b)  # 普通上下文：全 TEXT 类型
        xs.append(a); ts.append(b); ys.append(y)
    L = max(len(a) for a in xs)
    X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])

def batch_param(P, n, gen):
    xs, ts, ys = [], [], []
    for _ in range(n):
        c = int(torch.randint(0, len(P), (1,), generator=gen))
        ids = [QUERY] + list(P[c][0]); ty = [MQ] * len(ids)
        xs.append(ids); ts.append(ty); ys.append(LB + c)   # 固定映射：类别 c → 标签 c
    L = max(len(a) for a in xs)
    X = torch.full((n, L), 252, dtype=torch.long); T = torch.zeros((n, L), dtype=torch.long)
    for i, (a, b) in enumerate(zip(xs, ts)):
        X[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)
    return X, T, torch.tensor(ys), torch.tensor([len(a) - 1 for a in xs])

def train_eval(seed, kind, P):
    torch.manual_seed(seed)
    m = UnifiedTokenGPT(); opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 10); t0 = time.time()
    fn = batch_plain if kind == "B_plain_context" else batch_param
    for _ in range(STEPS):
        X, T, Y, pos = fn(P, BATCH, g)
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); tg = torch.Generator().manual_seed(999)
    with torch.no_grad():
        X, T, Y, pos = fn(P, 256, tg)
        pred = m(X, T)[torch.arange(len(X)), pos].argmax(-1)
        acc = round(float((pred == Y).float().mean()), 3)
    return {"seed": seed, "acc": acc, "elapsed_s": round(time.time() - t0, 1)}

def main():
    P = get_protos()
    res = {"note": "gate cut 2: A memory-typed tokens vs B plain context vs C no-memory vs D parametric; toy; NOT AGI/LLM",
           "A_memory_typed": {"file": "v52b_e3o_results.json", "accs": [1.0, 0.992, 1.0], "mean": 0.997},
           "B_plain_context": [], "D_parametric": []}
    for kind in ("B_plain_context", "D_parametric"):
        for s in SEEDS:
            r = train_eval(s, kind, P)
            res[kind].append(r)
            print(kind, json.dumps(r, ensure_ascii=False), flush=True)
    bm = round(sum(r["acc"] for r in res["B_plain_context"]) / 3, 3)
    dm = round(sum(r["acc"] for r in res["D_parametric"]) / 3, 3)
    res["B_mean"] = bm; res["D_mean"] = dm
    res["C_no_memory"] = {"file": "v54_e3q_results.json", "no_memory": 0.112, "corrupt": 0.128}
    res["A_minus_B"] = round(res["A_memory_typed"]["mean"] - bm, 3)
    res["passed_gate"] = bool(res["A_minus_B"] >= 0.10)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ("A_memory_typed", "B_mean", "D_mean", "A_minus_B", "passed_gate")}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
