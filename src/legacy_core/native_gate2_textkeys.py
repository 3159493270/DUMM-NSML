# -*- coding: utf-8 -*-
"""native_gate2_textkeys.py: pre-registered Gate 2 — real textbook question byte keys
(32-token keys, 16 answer-class slots, random answer mapping per episode), A full-field
multi-key reader vs B full context vs C no memory vs D parametric; 3 seeds; no comments."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from native_field_multikey import FieldDynMultiKey

OUT = os.path.join(HERE, "native_gate2_textkeys_results.json")
QFILE = os.path.join(os.path.dirname(HERE), "教材", "qa_家谱与来历.json")
SEEDS = [20261221, 20261222, 20261223]
N = 16; K = 32; BQ = 4; STEPS = 700; EVAL_EP = 50; TRAIN_SLOTS = 12


def load_keys():
    qs = json.load(open(QFILE, encoding="utf-8"))["questions"][:N]
    keys = []
    for q in qs:
        b = list(q["q"].encode("utf-8"))
        b = (b + [0] * K)[:K]
        keys.append(b)
    return torch.tensor(keys, dtype=torch.long), [q["q"] for q in qs]


KEYS, QS = load_keys()


def episode(g, fixed_vals=None):
    vals = fixed_vals if fixed_vals is not None else torch.randperm(N, generator=g) + 128
    field = torch.cat([KEYS, vals.unsqueeze(1)], dim=1).reshape(-1)
    qi = torch.randint(0, N, (BQ,), generator=g)
    return field, KEYS[qi], vals[qi] - 128, vals


def logits_at(m, inp, field_len):
    lg = m._op(inp)
    pos = [field_len + K * j + K - 1 for j in range(BQ)]
    return lg[torch.tensor(pos, dtype=torch.long)]


def train_A(seed, g):
    torch.manual_seed(seed)
    m = FieldDynMultiKey(K); m.train(); opt = torch.optim.Adam(m.parameters(), lr=3e-3); losses = []
    for step in range(1, STEPS + 1):
        field, qkeys, targets, _ = episode(g); m.field_ids = field
        ls = []
        for j in range(BQ):
            lg = m._op_multi(qkeys[j], True, True)[-1]
            ls.append(F.cross_entropy(lg[128:144][None], targets[j][None]))
        loss = torch.stack(ls).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
    return m, losses


def train_ctx(seed, g, use_field=True, fixed=False):
    torch.manual_seed(seed)
    m = FieldDynMultiKey(K); m.train(); opt = torch.optim.Adam(m.parameters(), lr=3e-3); losses = []
    fixed_vals = torch.randperm(N, generator=g) + 128
    m._fixed_vals = fixed_vals
    for step in range(1, STEPS + 1):
        if fixed:
            qi = torch.randint(0, TRAIN_SLOTS, (BQ,), generator=g)
            qkeys = KEYS[qi]; targets = fixed_vals[qi] - 128
            inp = qkeys.reshape(-1); field_len = 0
        else:
            field, qkeys, targets, _ = episode(g)
            inp = torch.cat([field, qkeys.reshape(-1)], 0) if use_field else qkeys.reshape(-1)
            field_len = field.numel() if use_field else 0
        lg = logits_at(m, inp, field_len)
        loss = F.cross_entropy(lg[:, 128:144], targets)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
    return m, losses


def eval_A(m, seed):
    g = torch.Generator().manual_seed(seed + 99); full = off = total = 0
    with torch.no_grad():
        for _ in range(EVAL_EP):
            field, qkeys, targets, _ = episode(g); m.field_ids = field
            for j in range(BQ):
                lg = m._op_multi(qkeys[j], True, True)[-1]
                if int(torch.argmax(lg[128:144])) == int(targets[j]): full += 1
                lg = m._op_multi(qkeys[j], True, False)[-1]
                if int(torch.argmax(lg[128:144])) == int(targets[j]): off += 1
                total += 1
    return round(full / total, 4), round(off / total, 4)


def eval_ctx(m, seed, use_field=True, fixed=False):
    g = torch.Generator().manual_seed(seed + 99); ex = total = 0
    with torch.no_grad():
        for _ in range(EVAL_EP):
            if fixed:
                qi = torch.randint(TRAIN_SLOTS, N, (BQ,), generator=g)
                qkeys = KEYS[qi]; targets = m._fixed_vals[qi] - 128
                inp = qkeys.reshape(-1); field_len = 0
            else:
                field, qkeys, targets, _ = episode(g)
                inp = torch.cat([field, qkeys.reshape(-1)], 0) if use_field else qkeys.reshape(-1)
                field_len = field.numel() if use_field else 0
            lg = logits_at(m, inp, field_len)
            ex += int((torch.argmax(lg[:, 128:144], dim=-1) == targets).sum()); total += BQ
    return round(ex / total, 4)


def main():
    res = {"note": "Gate 2 real textbook question-byte keys; 16 answer-class slots random mapping; A full multi-key reader vs B full context vs C no memory vs D parametric; no comments posted",
           "questions": QS, "task": {"slots": N, "key_len": K, "queries": BQ, "steps": STEPS, "eval_episodes": EVAL_EP, "chance": round(1 / N, 4)},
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
