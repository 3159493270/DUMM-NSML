# -*- coding: utf-8 -*-
"""DLMPA-R38: unified block on real A/B/C — fixed two-slot memory + mq/mo read + slow FFN/head.
Mixed episodes: mem (stage1 6 examples + query) and qonly (query-only + phase).
Base frozen except mq+mo+slow; no fast ΔW. 500 steps/phase; 3 seeds; CPU.
Pre-registered: DLMPA-R38-预注册-20261221.md. Diagnostic; not architecture proof."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dlmpa_r32_ffnslow as R32
import dlmpa_r10_context as R10

OUT = os.path.join(HERE, "dlmpa_r38_results.json")
SEEDS = [20261221, 20261222, 20261223]
PHASES = [260, 261, 262]; LB = 240; WRITE = 252; PAD = 252
STEPS, BATCH, LR = 500, 16, 1e-3
KEYS = ("mq", "mo")


def set_trainable(m):
    for n, p in m.named_parameters():
        p.requires_grad = ("slow" in n) or any(f".{k}." in n for k in KEYS)


def make_mem(phase_map, phase_id, n, gen):
    x1s, x2s, ys = [], [], []
    for _ in range(n):
        s1 = [R10.WRITE if hasattr(R10, "WRITE") else 250]
        for k in range(6):
            mod, toks = R10.TRAIN[k][int(torch.randint(0, len(R10.TRAIN[k]), (1,), generator=gen))]
            s1 += [mod] + toks + [LB + phase_map[k]]
        cls = int(torch.randint(0, 6, (1,), generator=gen))
        mod, toks = R10.TRAIN[cls][int(torch.randint(0, len(R10.TRAIN[cls]), (1,), generator=gen))]
        x1s.append(s1); x2s.append([mod] + toks + [phase_id]); ys.append(LB + phase_map[cls])
    L1 = max(len(a) for a in x1s); L2 = max(len(a) for a in x2s)
    X1 = torch.full((n, L1), PAD, dtype=torch.long); X2 = torch.full((n, L2), PAD, dtype=torch.long)
    for i, (a, b) in enumerate(zip(x1s, x2s)):
        X1[i, :len(a)] = torch.tensor(a); X2[i, :len(b)] = torch.tensor(b)
    return X1, X2, torch.tensor(ys, dtype=torch.long)


def make_qonly(phase_map, phase_ids, n, gen):
    xs, ys = [], []
    for _ in range(n):
        cls = int(torch.randint(0, 6, (1,), generator=gen))
        mod, toks = R10.TRAIN[cls][int(torch.randint(0, len(R10.TRAIN[cls]), (1,), generator=gen))]
        ph = int(torch.randint(0, len(phase_ids), (1,), generator=gen))
        xs.append([mod] + toks + [phase_ids[ph]]); ys.append(LB + phase_map[ph][cls])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def eval_mem(m, phase_id, mapping, device, n=64):
    m.eval(); g = torch.Generator().manual_seed(7000 + phase_id); X1, X2, Y = make_mem(mapping, phase_id, n, g)
    X1 = X1.to(device); X2 = X2.to(device); Y = Y.to(device)
    mems = m.encode(X1)
    pred = m.answer(X2, mems, use_mem=True, use_delta=False).argmax(-1)
    return round(float((pred == Y).float().mean()), 4)


@torch.no_grad()
def eval_qonly(m, phase_id, mapping, device, n=64):
    m.eval(); g = torch.Generator().manual_seed(8000 + phase_id)
    # test queries, use R10.TEST raw items
    xs, ys = [], []
    for _ in range(n):
        cls = int(torch.randint(0, 6, (1,), generator=g))
        mod, toks = R10.TEST[cls][int(torch.randint(0, len(R10.TEST[cls]), (1,), generator=g))]
        xs.append([mod] + toks + [phase_id]); ys.append(LB + mapping[cls])
    X = torch.tensor(xs, dtype=torch.long, device=device); Y = torch.tensor(ys, dtype=torch.long, device=device)
    pred = m.answer(X, None, use_mem=False, use_delta=False).argmax(-1)
    return round(float((pred == Y).float().mean()), 4)


def run(seed, device):
    torch.manual_seed(seed)
    m = R32.CombinedModel().to(device)
    set_trainable(m); m.train()
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=LR)
    maps = [torch.randperm(6, generator=torch.Generator().manual_seed(seed + 100 + i)).tolist() for i in range(3)]
    hist = []
    for pi, (pid, mapping) in enumerate(zip(PHASES, maps)):
        m.train()
        for step in range(STEPS):
            gen = torch.Generator().manual_seed(seed + 100000 * pi + step)
            # mem half: stage1 6 examples + query
            X1m, X2m, Y1 = make_mem(mapping, pid, BATCH // 2, gen)
            X1m = X1m.to(device); X2m = X2m.to(device); Y1 = Y1.to(device)
            mems = m.encode(X1m)
            loss_mem = F.cross_entropy(m.answer(X2m, mems, use_mem=True, use_delta=False), Y1)
            # qonly: current phase
            Xq, Yq = make_qonly([mapping], [pid], BATCH // 2, gen)
            Xq = Xq.to(device); Yq = Yq.to(device)
            loss_q = F.cross_entropy(m.answer(Xq, None, use_mem=False, use_delta=False), Yq)
            loss = loss_mem + loss_q
            # replay old qonly phases
            if pi > 0:
                old = torch.randint(0, pi, (1,), generator=torch.Generator().manual_seed(seed + 200000 + step)).item()
                Xo, Yo = make_qonly([maps[old]], [PHASES[old]], BATCH // 2, gen)
                Xo = Xo.to(device); Yo = Yo.to(device)
                loss = loss + F.cross_entropy(m.answer(Xo, None, use_mem=False, use_delta=False), Yo)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        hist.append({"phase": pi + 1,
                     "mem_ABC": [eval_mem(m, PHASES[j], maps[j], device) for j in range(3)],
                     "qonly_ABC": [eval_qonly(m, PHASES[j], maps[j], device) for j in range(3)]})
    final_mem = [eval_mem(m, PHASES[j], maps[j], device) for j in range(3)]
    final_q = [eval_qonly(m, PHASES[j], maps[j], device) for j in range(3)]
    return {"seed": seed, "maps": maps, "history": hist, "mem_ABC": final_mem, "qonly_ABC": final_q,
            "trainable_params": sum(p.numel() for p in trainable)}


def main():
    device = torch.device("cpu")
    res = {"note": "DLMPA-R38 unified block on real A/B/C: fixed two-slot memory + mq+mo read + slow FFN/head; mixed mem/qonly; no fast ΔW; diagnostic; not architecture proof",
           "pre_registration": "DLMPA-R38-预注册-20261221.md", "device": str(device),
           "steps_per_phase": STEPS, "batch": BATCH, "lr": LR, "seeds": SEEDS, "runs": []}
    for s in SEEDS:
        r = run(s, device); res["runs"].append(r)
        print("DONE", s, {"mem": r["mem_ABC"], "qonly": r["qonly_ABC"]}, flush=True)
    rows = []
    for r in res["runs"]:
        ok = bool(all(x >= .75 for x in r["mem_ABC"]) and all(x >= .75 for x in r["qonly_ABC"]))
        rows.append({"seed": r["seed"], "mem_ABC": r["mem_ABC"], "qonly_ABC": r["qonly_ABC"], "passed_seed": ok})
    res["gate_rows"] = rows; res["passed_prereg"] = bool(all(r["passed_seed"] for r in rows))
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"gate_rows": rows, "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
