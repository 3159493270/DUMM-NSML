# -*- coding: utf-8 -*-
"""loop_L0_O2_op2.py — Loop L0 / O2 pilot: operator-2 backbone comparison on Gate 2d task.

PILOT ONLY (1 seed 20261221; synthetic Gate 2d dev task; does NOT modify Gate 2d,
does NOT change shared native_* files, does NOT count as Gate pass).
Compares, with the SAME slot reader / dynamic bank / embedding / head / optimizer /
700 steps / batch / eval protocol:
  - gru1 : existing 1-layer GRU (exact FieldDynMultiKey base init order) = baseline
  - gru2 : same + a second 1-layer GRU applied on top (dropout=0)
  - tf1  : 1-layer causal TransformerEncoder (D=128, heads=4, ff=128, sinusoidal PE), GRU removed
  - tf2  : 2-layer version
Params are near-matched pairwise (tf1~gru1, tf2~gru2). CPU.
Metrics: A_full, A_memoff, B_context (if runnable), params, train/eval time, loss/grad stats.
"""
import json, math, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_dyn as D
from native_field_multikey import MultiSlotReader

OUT = os.path.join(HERE, "loop_L0_O2_results.json")
QFILE = os.path.join(os.path.dirname(HERE), "教材", "qa_家谱与来历.json")
GATE2D = os.path.join(HERE, "native_gate2d_results.json")

SEED = 20261221
N = 16; K = 32; BQ = 4; STEPS = 700; EVAL_EP = 50; TRAIN_SLOTS = 12; SCALE = 4.0
VARIANTS = ["gru1", "gru2", "tf1", "tf2"]
SMOKE = os.environ.get("OP2_SMOKE") == "1"
if SMOKE:
    STEPS = 4; EVAL_EP = 2

_PE_CACHE = {}
_MASK_CACHE = {}


def _pe(L, d, device):
    key = (L, d, str(device))
    if key not in _PE_CACHE:
        pos = torch.arange(L, dtype=torch.float32, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / d))
        pe = torch.zeros(L, d, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        _PE_CACHE[key] = pe
    return _PE_CACHE[key]


def _causal_mask(L, device):
    key = (L, str(device))
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)
    return _MASK_CACHE[key]


class Op2Model(D.NativeFieldDyn):
    """NativeFieldDyn (embed/dyn bank/head/buffers) + selectable backbone + same MultiSlotReader.

    Init order mirrors FieldDynMultiKey: super() -> slot_reader -> extra backbone module,
    so embed/dyn_in/dyn_out/head/slot_reader use identical RNG stream as the baseline for all variants.
    """

    def __init__(self, kind, key_len=K, score_scale=SCALE):
        super().__init__()
        self.kind = kind
        self.key_len = key_len
        self.score_scale = score_scale
        self.slot_reader = MultiSlotReader(D.D, key_len, score_scale)
        if kind == "gru1":
            pass
        elif kind == "gru2":
            self.gru2 = nn.GRU(D.D, D.D, num_layers=1, batch_first=True)
        elif kind in ("tf1", "tf2"):
            self.gru = None
            nl = int(kind[2:])
            self.tf = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=D.D, nhead=4, dim_feedforward=128,
                                           dropout=0.0, batch_first=True),
                num_layers=nl, enable_nested_tensor=False)
        else:
            raise ValueError(kind)

    def _backbone_h(self, inp):
        x = self.embed(inp)
        if self.kind == "gru1":
            h, _ = self.gru(x[None])
            return h[0]
        if self.kind == "gru2":
            h, _ = self.gru(x[None])
            h, _ = self.gru2(h)
            return h[0]
        L = x.shape[0]
        xin = (x + _pe(L, D.D, x.device))[None]
        return self.tf(xin, mask=_causal_mask(L, x.device))[0]

    def _op(self, inp):
        h = self._backbone_h(inp)
        pre = h @ self.dyn_in.t()
        act = F.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + act @ self.dyn_out.t()
        return self.head(h2)

    def _op_multi(self, inp, mem_on=True, use_slots=True):
        h = self._backbone_h(inp)
        if use_slots and mem_on and self.field_ids.numel() >= self.key_len + 1:
            h = h + self.slot_reader(h, self.field_ids, self.embed, inp)
        pre = h @ self.dyn_in.t()
        act = F.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + act @ self.dyn_out.t()
        return self.head(h2)


def load_keys():
    qs = json.load(open(QFILE, encoding="utf-8"))["questions"][:N]
    keys = []
    for q in qs:
        b = list(q["q"].encode("utf-8"))
        keys.append((b + [0] * K)[:K])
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


def _loss_stats(losses, gnorms, nonfinite):
    def mean(x): return sum(x) / max(1, len(x))
    def std(x):
        if len(x) <= 1: return 0.0
        mu = mean(x); return (sum((v - mu) ** 2 for v in x) / len(x)) ** 0.5
    last = losses[-100:]
    first = losses[:100]
    glast = gnorms[-100:]
    return {
        "loss_first100_mean": round(mean(first), 4),
        "loss_last100_mean": round(mean(last), 4),
        "loss_last100_std": round(std(last), 4),
        "grad_norm_last100_mean": round(mean(glast), 4),
        "grad_norm_last100_max": round(max(glast) if glast else 0.0, 4),
        "nonfinite_steps": int(nonfinite),
    }


def _ep_stats(accs):
    mu = sum(accs) / max(1, len(accs))
    sd = (sum((a - mu) ** 2 for a in accs) / max(1, len(accs))) ** 0.5
    return round(mu, 4), round(sd, 4)


def train_A(kind, seed, g):
    torch.manual_seed(seed)
    m = Op2Model(kind); m.train()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []; gnorms = []; nonfinite = 0
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        field, qkeys, targets, _ = episode(g); m.field_ids = field
        ls = []
        for j in range(BQ):
            lg = m._op_multi(qkeys[j], True, True)[-1]
            ls.append(F.cross_entropy(lg[128:144][None], targets[j][None]))
        loss = torch.stack(ls).mean()
        opt.zero_grad(); loss.backward()
        gnorms.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)))
        opt.step()
        lv = float(loss.detach()); losses.append(lv)
        if not math.isfinite(lv): nonfinite += 1
    return m, losses, gnorms, nonfinite, time.perf_counter() - t0


def eval_A(m, seed):
    g = torch.Generator().manual_seed(seed + 99)
    full = off = total = 0
    ep_full = []; ep_off = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(EVAL_EP):
            field, qkeys, targets, _ = episode(g); m.field_ids = field
            cf = co = 0
            for j in range(BQ):
                lg = m._op_multi(qkeys[j], True, True)[-1]
                ch = int(torch.argmax(lg[128:144]) == targets[j]); full += ch; cf += ch
                lg = m._op_multi(qkeys[j], True, False)[-1]
                co_j = int(torch.argmax(lg[128:144]) == targets[j])
                co += co_j; off += co_j
            total += BQ
            ep_full.append(cf / BQ); ep_off.append(co / BQ)
    return full / total, off / total, ep_full, ep_off, time.perf_counter() - t0


def train_ctx_B(kind, seed, g):
    torch.manual_seed(seed)
    m = Op2Model(kind); m.train()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    fixed_vals = torch.randperm(N, generator=g) + 128
    m._fixed_vals = fixed_vals
    losses = []; gnorms = []; nonfinite = 0
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        field, qkeys, targets, _ = episode(g)
        inp = torch.cat([field, qkeys.reshape(-1)], 0)
        field_len = field.numel()
        lg = logits_at(m, inp, field_len)
        loss = F.cross_entropy(lg[:, 128:144], targets)
        opt.zero_grad(); loss.backward()
        gnorms.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)))
        opt.step()
        lv = float(loss.detach()); losses.append(lv)
        if not math.isfinite(lv): nonfinite += 1
    return m, losses, gnorms, nonfinite, time.perf_counter() - t0


def eval_ctx_B(m, seed):
    g = torch.Generator().manual_seed(seed + 99)
    ex = total = 0
    ep_acc = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(EVAL_EP):
            field, qkeys, targets, _ = episode(g)
            inp = torch.cat([field, qkeys.reshape(-1)], 0)
            field_len = field.numel()
            lg = logits_at(m, inp, field_len)
            c = int((torch.argmax(lg[:, 128:144], dim=-1) == targets).sum()); ex += c; total += BQ
            ep_acc.append(c / BQ)
    return ex / total, ep_acc, time.perf_counter() - t0


def main():
    t_all = time.perf_counter()
    res = {
        "note": ("Loop L0 / O2 PILOT ONLY: 1 seed 20261221; Gate 2d synthetic task (16 slots, 32-token keys, "
                 "score_scale=4.0, 700 steps, 4 queries/step, 50 eval episodes); same slot reader / dyn bank / "
                 "embed / head / optimizer / data across backbones; CPU. Does NOT modify Gate 2d, does NOT "
                 "change shared native_* files, NOT a formal holdout, NOT a Gate pass. P17/R15/clean32/qa_probe "
                 "are spent and not used here."),
        "pilot": True, "seed": SEED, "task": {"slots": N, "key_len": K, "queries_per_step": BQ,
                                               "steps": STEPS, "eval_episodes": EVAL_EP,
                                               "eval_examples_A_full": EVAL_EP * BQ,
                                               "eval_examples_A_memoff": EVAL_EP * BQ,
                                               "eval_examples_B": EVAL_EP * BQ,
                                               "chance": round(1 / N, 4),
                                               "score_scale": SCALE, "train_slots_for_D_unused": TRAIN_SLOTS,
                                               "questions": QS},
        "backbones": {
            "gru1": "existing 1-layer GRU D=128 (FieldDynMultiKey baseline init order)",
            "gru2": "same first GRU layer + second 1-layer GRU on top (dropout=0)",
            "tf1": "1-layer causal TransformerEncoder, D=128, heads=4, ff=128, sinusoidal PE, dropout=0; GRU removed",
            "tf2": "2-layer causal TransformerEncoder, D=128, heads=4, ff=128, sinusoidal PE, dropout=0; GRU removed",
        },
        "smoke": bool(SMOKE),
        "runs": {},
    }
    if SMOKE:
        print("SMOKE MODE steps", STEPS, "eval_ep", EVAL_EP, flush=True)
    for kind in VARIANTS:
        row = {"backbone": kind}
        t_v = time.perf_counter()
        # --- A task (with slot reader) ---
        torch.manual_seed(SEED)
        mA_probe = Op2Model(kind)
        params_A = sum(p.numel() for p in mA_probe.parameters())
        del mA_probe
        mA, la, ga, nfa, tA = train_A(kind, SEED, torch.Generator().manual_seed(SEED + 11))
        a_full, a_off, ep_full, ep_off, tAe = eval_A(mA, SEED)
        a_full_ep_mean, a_full_ep_std = _ep_stats(ep_full)
        a_off_ep_mean, a_off_ep_std = _ep_stats(ep_off)
        row.update({
            "params": params_A,
            "A_full": round(a_full, 4), "A_memoff": round(a_off, 4),
            "A_gap_full_minus_memoff": round(a_full - a_off, 4),
            "A_full_ep_std": a_full_ep_std, "A_memoff_ep_std": a_off_ep_std,
            "A_train_s": round(tA, 2), "A_eval_s": round(tAe, 2),
            "A_loss": _loss_stats(la, ga, nfa),
            "A_active": int(mA.dyn_active.sum()),
        })
        # --- B task (backbone-only context over full field + query tokens) ---
        mB, lb, gb, nfb, tB = train_ctx_B(kind, SEED, torch.Generator().manual_seed(SEED + 11))
        b_ctx, ep_b, tBe = eval_ctx_B(mB, SEED)
        b_ep_mean, b_ep_std = _ep_stats(ep_b)
        row.update({
            "B_context": round(b_ctx, 4), "B_ep_std": b_ep_std,
            "B_train_s": round(tB, 2), "B_eval_s": round(tBe, 2),
            "B_loss": _loss_stats(lb, gb, nfb),
            "total_s": round(time.perf_counter() - t_v, 2),
        })
        res["runs"][kind] = row
        print("VARIANT", kind, json.dumps(row, ensure_ascii=False), flush=True)
    # --- baseline reproduction check against native Gate 2d seed 20261221 ---
    try:
        g2 = json.load(open(GATE2D, encoding="utf-8"))
        ref = [r for r in g2["runs"] if r["seed"] == SEED][0]
        base = res["runs"]["gru1"]
        chk = {
            "ref_seed": SEED,
            "A_full_ref": ref["A_full"], "A_full_here": base["A_full"],
            "A_memoff_ref": ref["A_memoff"], "A_memoff_here": base["A_memoff"],
            "B_context_ref": ref["B_context"], "B_context_here": base["B_context"],
            "params_ref": ref["params"], "params_here": base["params"],
            "match_A_full": abs(ref["A_full"] - base["A_full"]) < 1e-9,
            "match_A_memoff": abs(ref["A_memoff"] - base["A_memoff"]) < 1e-9,
            "match_B_context": abs(ref["B_context"] - base["B_context"]) < 1e-9,
            "match_params": ref["params"] == base["params"],
        }
        res["baseline_check_gate2d_seed_20261221"] = chk
    except Exception as e:  # pragma: no cover
        res["baseline_check_gate2d_seed_20261221"] = {"error": repr(e)}
    res["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    res["torch"] = {"version": torch.__version__, "threads": int(torch.get_num_threads())}
    res["caveat"] = ("1-seed pilot on Gate 2d synthetic dev task; differences within ~1 std binomial noise "
                     "(200 eval examples, chance .0625) must not be read as gains; no Gate pass; next round "
                     "requires a fresh untouched holdout + 3 seeds + strong baselines.")
    if not SMOKE:
        open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"summary": {k: {"params": v["params"], "A_full": v["A_full"],
                                                 "A_memoff": v["A_memoff"], "B_context": v["B_context"],
                                                 "A_train_s": v["A_train_s"], "B_train_s": v["B_train_s"]}
                                            for k, v in res["runs"].items()},
                                "baseline_check": res.get("baseline_check_gate2d_seed_20261221"),
                                "total_elapsed_s": res["total_elapsed_s"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
