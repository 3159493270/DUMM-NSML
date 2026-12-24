# -*- coding: utf-8 -*-
"""闸门实验：A 记忆原生 token vs B 普通上下文 / C 无记忆 / D 参数化；SchoolL1GPT；3 seeds。
只按预注册 `asst-gate-闸门实验-预注册-20261221.md` 跑，不改判据。"""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from asst_school_L1 import SchoolL1GPT
from v51_e3l_mixed12 import get_protos

OUT = os.path.join(HERE, "asst_gate_results.json")
V = 512; LB = 240; WRITE = 250; QUERY = 251; PAD = 252; MKEY = 253; MVAL = 254; MQUERY = 255
STEPS = 300; BATCH = 16; LR = 5e-4; N_EVAL = 256
SEEDS = [20261221, 20261222, 20261223]
M1 = list(range(9)); M2 = [(j + 3) % 9 for j in range(9)]


def make_device():
    try:
        import torch_directml
        return torch_directml.device()
    except Exception as ex:
        print("CPU fallback:", ex, flush=True); return torch.device("cpu")


def mem_block(P, mapping, variant):
    if variant == "A":
        ids = [WRITE]
        for j, (p, _) in enumerate(P):
            ids += [MKEY] + list(p) + [MVAL, LB + mapping[j]]
        return ids
    if variant == "B":
        ids = []
        for j, (p, _) in enumerate(P):
            ids += list(p) + [LB + mapping[j]]
        return ids
    return []


def ep_single(P, mapping, q, variant):
    ids = mem_block(P, mapping, variant)
    if variant == "A": ids += [MQUERY] + list(P[q][0])
    else: ids += list(P[q][0])
    return ids, LB + mapping[q]


def ep_multi(P, mapping, qs, variant):
    ids = mem_block(P, mapping, variant); pos = []; ys = []
    for q in qs:
        if variant == "A": ids += [MQUERY] + list(P[q][0])
        else: ids += list(P[q][0])
        pos.append(len(ids) - 1); ys.append(LB + mapping[q])
    return ids, pos, ys


def pad_batch(items, maxlen=None):
    """items: list of (ids, ...) -> X [B,L] padded; returns X and item list."""
    L = max(len(it[0]) for it in items) if maxlen is None else maxlen
    X = torch.full((len(items), L), PAD, dtype=torch.long)
    for i, it in enumerate(items): X[i, :len(it[0])] = torch.tensor(it[0], dtype=torch.long)
    return X


def train_one(variant, seed, P, mapping_mode="random", fixed_map=None, steps=STEPS, batch=BATCH, device=None):
    torch.manual_seed(seed)
    m = SchoolL1GPT(V).to(device); opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 1000)
    for step in range(steps):
        items = []; pos = []; ys = []
        for _ in range(batch):
            if mapping_mode == "random": mapping = torch.randperm(len(P), generator=g).tolist()
            else: mapping = fixed_map
            q = int(torch.randint(0, len(P), (1,), generator=g))
            ids, y = ep_single(P, mapping, q, variant) if variant in ("A", "B", "C") else ep_single(P, mapping, q, "D")
            items.append((ids,)); pos.append(len(ids) - 1); ys.append(y)
        X = pad_batch(items).to(device)
        logits = m(X)[torch.arange(len(items)), torch.tensor(pos)]
        loss = F.cross_entropy(logits, torch.tensor(ys, dtype=torch.long).to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def eval_single(m, P, variant, mapping_mode="random", fixed_map=None, n=N_EVAL, seed=9999, device=None):
    m.eval(); g = torch.Generator().manual_seed(seed); items = []; pos = []; ys = []
    for _ in range(n):
        if mapping_mode == "random": mapping = torch.randperm(len(P), generator=g).tolist()
        else: mapping = fixed_map
        q = int(torch.randint(0, len(P), (1,), generator=g))
        if variant == "D": ids = list(P[q][0])
        else: ids, y = ep_single(P, mapping, q, variant)
        if variant == "D": y = LB + mapping[q]
        items.append((ids,)); pos.append(len(ids) - 1); ys.append(y)
    X = pad_batch(items).to(device)
    logits = m(X)[torch.arange(len(items)), torch.tensor(pos)]
    pred = logits.argmax(-1).cpu(); ys_t = torch.tensor(ys)
    return round(float((pred == ys_t).float().mean()), 4)


@torch.no_grad()
def eval_multi(m, P, variant, n=N_EVAL, seed=9999, device=None, qn=3):
    m.eval(); g = torch.Generator().manual_seed(seed); items = []; pos = []; ys = []
    for _ in range(n):
        mapping = torch.randperm(len(P), generator=g).tolist()
        qs = torch.randperm(len(P), generator=g).tolist()[:qn]
        ids, p3, y3 = ep_multi(P, mapping, qs, variant)
        items.append((ids,)); pos.append(p3); ys.append(y3)
    X = pad_batch(items).to(device)
    logits = m(X)[torch.arange(len(items))[:, None], torch.tensor(pos)].argmax(-1).cpu()
    ys_t = torch.tensor(ys)
    return round(float((logits == ys_t).float().mean()), 4)


def main():
    device = make_device(); P9 = get_protos()
    print("protos", len(P9), "lens", [len(p[0]) for p in P9], "device", device, flush=True)
    res = {"note": "gate A/B/C/D: memory-native token vs plain context vs no-memory vs parametric; SchoolL1GPT 6.85M; 3 seeds; toy; not AGI/LLM",
           "pre_registration": "asst-gate-闸门实验-预注册-20261221.md", "device": str(device),
           "model": {"V": V, "D": 300, "layers": 6, "heads": 4, "FF": 1200, "MAXLEN": 512, "params": sum(p.numel() for p in SchoolL1GPT(V).parameters())},
           "steps": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS,
           "defs": {"A": "WRITE + MKEY key MVAL label pairs + MQUERY query", "B": "raw key label pairs + query tokens, no markers",
                    "C": "query only (random mapping)", "D": "query only, fixed M1 mapping"},
           "runs": {"full": {"A": [], "B": [], "C": [], "D_M1": []},
                    "leave_out_audio": {"A": [], "B": []},
                    "write_once_3q": {"A": [], "B": []},
                    "swap": {"A_M2": [], "B_M2": [], "D_M1": [], "D_M2": []}},
           "seed_details": []}
    for seed in SEEDS:
        t0 = time.time()
        m = {}
        m["A"] = train_one("A", seed, P9, "random", device=device)
        m["B"] = train_one("B", seed, P9, "random", device=device)
        m["C"] = train_one("C", seed, P9, "random", device=device)
        m["D"] = train_one("D", seed, P9, "fixed", fixed_map=M1, device=device)
        full = {"A": eval_single(m["A"], P9, "A", "random", device=device),
                "B": eval_single(m["B"], P9, "B", "random", device=device),
                "C": eval_single(m["C"], P9, "C", "random", device=device),
                "D_M1": eval_single(m["D"], P9, "D", "fixed", fixed_map=M1, device=device)}
        # leave-one-modality: train A/B on 6 text+image prototypes, test 9
        P6 = P9[:6]
        mA6 = train_one("A", seed, P6, "random", device=device)
        mB6 = train_one("B", seed, P6, "random", device=device)
        leave = {"A": eval_single(mA6, P9, "A", "random", device=device),
                 "B": eval_single(mB6, P9, "B", "random", device=device)}
        # write once then 3 questions (models trained single query only)
        three = {"A": eval_multi(m["A"], P9, "A", device=device, qn=3),
                 "B": eval_multi(m["B"], P9, "B", device=device, qn=3)}
        swap = {"A_M2": eval_single(m["A"], P9, "A", "fixed", fixed_map=M2, device=device),
                "B_M2": eval_single(m["B"], P9, "B", "fixed", fixed_map=M2, device=device),
                "D_M1": full["D_M1"],
                "D_M2": eval_single(m["D"], P9, "D", "fixed", fixed_map=M2, device=device)}
        for k, v in full.items(): res["runs"]["full"][k].append(v)
        for k, v in leave.items(): res["runs"]["leave_out_audio"][k].append(v)
        for k, v in three.items(): res["runs"]["write_once_3q"][k].append(v)
        for k, v in swap.items(): res["runs"]["swap"][k].append(v)
        res["seed_details"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1), "full": full,
                                    "leave": leave, "three": three, "swap": swap})
        print("SEED", seed, {"full": full, "leave": leave, "three": three, "swap": swap, "s": round(time.time() - t0, 1)}, flush=True)
    means = {}
    for block, d in res["runs"].items():
        means[block] = {k: round(sum(v) / len(v), 4) for k, v in d.items()}
    res["means"] = means
    # pre-registered gate: per seed A-B >= .10 on both leave and 3q; A swap >= .75 and >= A_full - .10
    gate_rows = []
    for i, sd in enumerate(res["seed_details"]):
        d_leave = sd["leave"]["A"] - sd["leave"]["B"]
        d_three = sd["three"]["A"] - sd["three"]["B"]
        a_swap = sd["swap"]["A_M2"]; a_full = sd["full"]["A"]
        ok = bool(d_leave >= 0.10 and d_three >= 0.10 and a_swap >= 0.75 and a_swap >= a_full - 0.10)
        gate_rows.append({"seed": sd["seed"], "diff_leave": round(d_leave, 4), "diff_three": round(d_three, 4),
                          "A_swap_M2": a_swap, "A_full": a_full, "passed_seed": ok})
    res["gate_rows"] = gate_rows
    res["passed_prereg"] = bool(all(r["passed_seed"] for r in gate_rows))
    res["conclusion"] = "值得继续（才开 L2）" if res["passed_prereg"] else "闸门未过：停 L1MM 教学迭代，写负结果进账，报他"
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"means": means, "gate_rows": gate_rows, "passed_prereg": res["passed_prereg"], "conclusion": res["conclusion"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
