# -*- coding: utf-8 -*-
"""native_gate1b_multikey.py: pre-registered Gate 1b — multi-token (4-token) keys,
full-field multi-slot reader A vs B full context vs C no memory vs D parametric; 3 seeds.
No comments posted."""
import json, os, sys, random, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from native_field_multikey import FieldDynMultiKey

OUT = os.path.join(HERE, "native_gate1b_results.json")
SEEDS = [20261221, 20261222, 20261223]
N = 64; K = 4; BQ = 8; STEPS = 1000; EVAL_EP = 100; TRAIN_KEYS = 48


def episode(g):
    seen = set(); keys = []
    while len(keys) < N:
        seq = tuple(int(x) for x in torch.randint(0, 128, (K,), generator=g).tolist())
        if seq not in seen:
            seen.add(seq); keys.append(seq)
    keys = torch.tensor(keys, dtype=torch.long)
    vals = torch.randperm(N, generator=g) + 128
    field = torch.cat([keys, vals.unsqueeze(1)], dim=1).reshape(-1)
    qi = torch.randint(0, N, (BQ,), generator=g)
    return field, keys[qi], vals[qi] - 128


def logits_at_query(m, inp, field_len):
    lg = m._op(inp)
    pos = [field_len + K * j + K - 1 for j in range(BQ)]
    return lg[torch.tensor(pos, dtype=torch.long)]


def train_A(seed, g):
    torch.manual_seed(seed)
    m = FieldDynMultiKey(K); m.train(); opt = torch.optim.Adam(m.parameters(), lr=3e-3); losses = []
    for step in range(1, STEPS + 1):
        field, qkeys, targets = episode(g); m.field_ids = field
        ls = []
        for j in range(BQ):
            lg = m._op_multi(qkeys[j], mem_on=True, use_slots=True)[-1]
            ls.append(F.cross_entropy(lg[128:192][None], targets[j][None]))
        loss = torch.stack(ls).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
    return m, losses


def train_ctx(seed, g, use_field=True, fixed=False):
    torch.manual_seed(seed)
    m = FieldDynMultiKey(K); m.train(); opt = torch.optim.Adam(m.parameters(), lr=3e-3); losses = []
    # fixed mapping for D: 64 fixed keys/values
    seen = set(); keys = []
    while len(keys) < N:
        seq = tuple(int(x) for x in torch.randint(0, 128, (K,), generator=g).tolist())
        if seq not in seen:
            seen.add(seq); keys.append(seq)
    keys = torch.tensor(keys, dtype=torch.long)
    vals = torch.randperm(N, generator=g) + 128
    m._fixed_keys = keys; m._fixed_vals = vals
    for step in range(1, STEPS + 1):
        if fixed:
            qi = torch.randint(0, TRAIN_KEYS, (BQ,), generator=g)
            qkeys = keys[qi]; targets = vals[qi] - 128
            inp = qkeys.reshape(-1); field_len = 0
        else:
            field, qkeys, targets = episode(g)
            inp = torch.cat([field, qkeys.reshape(-1)], 0) if use_field else qkeys.reshape(-1)
            field_len = field.numel() if use_field else 0
        lg = logits_at_query(m, inp, field_len)
        loss = F.cross_entropy(lg[:, 128:192], targets)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
    return m, losses


def eval_A(m, seed):
    g = torch.Generator().manual_seed(seed + 99); full = off = total = 0
    with torch.no_grad():
        for _ in range(EVAL_EP):
            field, qkeys, targets = episode(g); m.field_ids = field
            for j in range(BQ):
                lg = m._op_multi(qkeys[j], True, True)[-1]
                if int(torch.argmax(lg[128:192])) == int(targets[j]): full += 1
                lg = m._op_multi(qkeys[j], True, False)[-1]
                if int(torch.argmax(lg[128:192])) == int(targets[j]): off += 1
                total += 1
    return round(full / total, 4), round(off / total, 4)


def eval_ctx(m, seed, use_field=True, fixed=False):
    g = torch.Generator().manual_seed(seed + 99); ex = total = 0
    with torch.no_grad():
        for _ in range(EVAL_EP):
            if fixed:
                qi = torch.randint(TRAIN_KEYS, N, (BQ,), generator=g)
                qkeys = m._fixed_keys[qi]; targets = m._fixed_vals[qi] - 128
                inp = qkeys.reshape(-1); field_len = 0
            else:
                field, qkeys, targets = episode(g)
                inp = torch.cat([field, qkeys.reshape(-1)], 0) if use_field else qkeys.reshape(-1)
                field_len = field.numel() if use_field else 0
            lg = logits_at_query(m, inp, field_len)
            pred = torch.argmax(lg[:, 128:192], dim=-1)
            ex += int((pred == targets).sum()); total += BQ
    return round(ex / total, 4)


def main():
    res = {"note": "Gate 1b pre-registered: 4-token keys, 64 slots, A full-field multi-slot reader vs B full context vs C no memory vs D fixed-mapping; no comments posted",
           "task": {"slots": N, "key_len": K, "queries": BQ, "steps": STEPS, "eval_episodes": EVAL_EP, "chance": round(1 / N, 4)},
           "seeds": SEEDS, "runs": []}
    for seed in SEEDS:
        t0 = time.time(); g = torch.Generator().manual_seed(seed + 11)
        mA, la = train_A(seed, torch.Generator().manual_seed(seed + 11)); a_full, a_off = eval_A(mA, seed)
        mB, lb = train_ctx(seed, torch.Generator().manual_seed(seed + 11), True, False); b = eval_ctx(mB, seed, True, False)
        mC, lc = train_ctx(seed, torch.Generator().manual_seed(seed + 11), False, False); c = eval_ctx(mC, seed, False, False)
        mD, ld = train_ctx(seed, torch.Generator().manual_seed(seed + 11), False, True); d = eval_ctx(mD, seed, False, True)
        row = {"seed": seed, "A_full": a_full, "A_memoff": a_off, "B_context": b, "C_nomem": c, "D_parametric_heldout": d,
               "params": sum(p.numel() for p in mA.parameters()), "active_A": int(mA.dyn_active.sum()),
               "loss_A_last100": round(sum(la[-100:]) / 100, 4), "loss_B_last100": round(sum(lb[-100:]) / 100, 4),
               "loss_C_last100": round(sum(lc[-100:]) / 100, 4), "loss_D_last100": round(sum(ld[-100:]) / 100, 4),
               "elapsed_s": round(time.time() - t0, 1)}
        res["runs"].append(row); print("SEED", seed, row, flush=True)
    def vals(k): return [r[k] for r in res["runs"]]
    res["summary"] = {k: {"mean": round(sum(vals(k)) / 3, 4),
                          "std": round((sum((x - sum(vals(k)) / 3) ** 2 for x in vals(k)) / 3) ** 0.5, 4)} for k in
                      ("A_full", "A_memoff", "B_context", "C_nomem", "D_parametric_heldout")}
    res["passed_prereg"] = bool(res["summary"]["A_full"]["mean"] >= .75 and
                                res["summary"]["A_full"]["mean"] >= res["summary"]["B_context"]["mean"] + .10 and
                                res["summary"]["A_full"]["mean"] >= res["summary"]["C_nomem"]["mean"] + .20 and
                                res["summary"]["A_full"]["mean"] - res["summary"]["A_memoff"]["mean"] >= .10)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"summary": res["summary"], "passed_prereg": res["passed_prereg"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
