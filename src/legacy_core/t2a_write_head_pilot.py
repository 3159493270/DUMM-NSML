# -*- coding: utf-8 -*-
"""t2a_write_head_pilot.py — T2a pre-study pilot: model writes its own memory tokens.

STATUS (Loop L6, W-T2a): pre-registration + minimal smoke skeleton. SMOKE ONLY.
- NOT a formal T2a gate pass. Formal T2a per W4 roadmap needs Gate2c passed + same
  car/task + a separate formal pre-registration. This file is the independent
  synthetic pre-study T2A-SynthKV1 (see t2a_pre_registration.md).
- T2b (write/skip decision) and T2c (feedback-driven rewrite) are NOT implemented.
- Reuses shared NSML field/reader classes READ-ONLY
  (native_field_multikey.FieldDynMultiKey, native_unified_dyn, native_unified_small).
  It does NOT modify shared code/data/checkpoints.
- No spent sets (P17/R15/clean32/fam_clean11/qa_probe/fresh24/fresh25) are read or
  used; the task is generated from fixed seeds only.
- No network, no comments/publishing, no "AGI/large model" claims.

Task T2A-SynthKV1 (synthetic, reproducible):
  vocab layout: key pool tokens 0..127, value tokens 128..143, explicit T2a
  write-stage cue token 250 (not a T2b decision cue).
  episode: 16 slots; keys = 16 distinct sampled from 0..127; values =
  permutation(128..143); facts = random-ordered (key,value) pairs; Q queries = random keys.
  write phase: fact input [WRITE, key, value] -> GRU hidden -> write_head
  (+ GRUCell decoder) greedy emits [key, value] -> written into the internal
  field_ids ONLY through `write_from_head()` (source asserted "write_head").
  query phase: ONLY the query key token is given (no value/label input);
  full-field multi-slot reader reads the field and predicts the value token.
  controls: model_write / script_write / no_write / random_write /
  corrupt_write / zero_field / memoff.

Audit hooks:
  * `T2AWriteField.__setattr__` raises (and increments
    audit_counts["direct_script_writes"]) on any direct `field_ids = ...`
    assignment outside the audited write methods.
  * candidate field tokens come from write-head greedy output; ledger records
    {source, step, seed, tokens, input_hash, model_hash}.
  * eval replay re-runs greedy write from the same model/facts and checks 1:1
    equality with the field/ledger; query-phase inputs are scanned for value tokens.
  * script only builds data and losses; no target tokens are written to the field
    in the candidate path.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from native_field_multikey import FieldDynMultiKey
import native_unified_dyn as UD
import native_unified_small as US

# ---- task / model constants (frozen in t2a_pre_registration.md) ----
DIM = UD.D                 # 128 (shared NSML car D)
VOCAB = US.V               # 261 (shared NSML car vocab)
KEY_LO, KEY_POOL = 0, 128  # key pool tokens 0..127; 16 distinct sampled per episode
VAL_LO, VAL_N = 128, 16    # value tokens 128..143
WRITE_CUE = 250            # explicit T2a write-stage cue (T2b removes cues)
N_SLOTS = 16               # memory slots per episode
KEY_LEN = 1                # slot = [key, value] (2 tokens)
Q_PER_EP = 8               # queries per episode
SCORE_SCALE = 4.0          # same sharper reader as Gate 2d
CHANCE = 1.0 / VAL_N       # 0.0625
LR = 3e-3
LAMBDA_WRITE = 1.0
GRAD_CLIP = 1.0

# full pre-registered pre-study configuration (NOT run in Loop L6)
FULL_SEEDS = [20261225, 20261226, 20261227]
FULL_STEPS = 1000
FULL_EVAL_EP = 50
# smoke configuration (this round only)
SMOKE_SEEDS = [20261225]
SMOKE_STEPS = 80
SMOKE_EVAL_EP = 4

OUT_SMOKE = os.path.join(HERE, "t2a_smoke_results.json")
OUT_FULL = os.path.join(HERE, "t2a_pilot_results.json")  # future round only
PREREG = os.path.join(HERE, "t2a_pre_registration.md")

CONTROLS = ["model_write", "script_write", "no_write", "random_write",
            "corrupt_write", "zero_field", "memoff"]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def file_sha256(path):
    try:
        with open(path, "rb") as f:
            return sha256_bytes(f.read())
    except OSError:
        return None


def tensor_hash(t):
    t = torch.as_tensor(t).detach().cpu().contiguous()
    return sha256_bytes(t.numpy().tobytes())[:32]


def param_hash(model):
    """sha256 over learned parameters only (buffers such as field_ids excluded)."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class T2AWriteField(FieldDynMultiKey):
    """Shared NSML field/reader car + write head that emits its own memory tokens."""

    def __init__(self, key_len=KEY_LEN, score_scale=SCORE_SCALE):
        super().__init__(key_len=key_len, score_scale=score_scale)
        self.write_head = nn.Linear(DIM, VOCAB)
        self.write_cell = nn.GRUCell(DIM, DIM)
        self._audit_counts = {name: 0 for name in CONTROLS}
        self._audit_counts["direct_script_writes"] = 0
        self._allow_field_write = False
        self.ledger = []

    # ---- audit hook: candidate/control field writes only via audited methods ----
    def __setattr__(self, name, value):
        if name == "field_ids" and "field_ids" in getattr(self, "_buffers", {}):
            if not getattr(self, "_allow_field_write", False):
                counts = self.__dict__.get("_audit_counts")
                if isinstance(counts, dict):
                    counts["direct_script_writes"] = int(counts.get("direct_script_writes", 0)) + 1
                raise AssertionError(
                    "T2A audit: direct field_ids assignment outside audited write method")
        super().__setattr__(name, value)

    def _set_field_guarded(self, flat):
        self._allow_field_write = True
        try:
            self.field_ids = flat
        finally:
            self._allow_field_write = False

    # ---- audited field writers ----
    def write_from_head(self, tokens, *, step, seed, input_hash, model_hash,
                        source="write_head"):
        """CANDIDATE write entrance: only write-head emitted tokens may enter the field."""
        if source != "write_head":
            raise AssertionError("candidate field writes must have source='write_head'")
        tokens = torch.as_tensor(tokens, dtype=torch.long).detach()
        if tokens.dim() != 2 or tokens.shape[1] != self.key_len + 1:
            raise AssertionError(f"bad write token shape {tuple(tokens.shape)}")
        if tokens.numel() == 0 or int(tokens.min()) < 0 or int(tokens.max()) >= VOCAB:
            raise AssertionError("write tokens out of vocab range")
        flat = tokens.reshape(-1).clone()
        self._set_field_guarded(flat)
        rows = tokens.tolist()
        for row in rows:
            self.ledger.append({
                "source": "write_head", "step": int(step), "seed": int(seed),
                "tokens": [int(x) for x in row],
                "input_hash": str(input_hash), "model_hash": str(model_hash),
            })
        self._audit_counts["model_write"] += 1
        return int(flat.numel())

    def write_control(self, tokens, *, source):
        """Labeled CONTROL field writer (oracle/random/corrupt/empty). Never candidate."""
        if source not in ("script_write", "random_write", "corrupt_write",
                          "zero_field", "no_write", "memoff"):
            raise AssertionError(f"unknown control source {source!r}")
        flat = torch.as_tensor(tokens, dtype=torch.long).detach().reshape(-1).clone()
        self._set_field_guarded(flat)
        self.ledger.append({"source": "control:" + source, "control": True,
                            "len": int(flat.numel())})
        self._audit_counts[source] += 1
        return int(flat.numel())

    # ---- write head forward ----
    def write_encode(self, facts):
        """facts: [N, 3] = [WRITE_CUE, key, value]; returns final GRU hidden and key logits."""
        emb = self.embed(facts)                 # [N, 3, D]
        h, _ = self.gru(emb)                    # [N, 3, D]
        h = h[:, -1]                            # [N, D]
        logits_k = self.write_head(h)           # [N, V]
        return h, logits_k

    def write_loss_and_tokens(self, facts):
        """Write CE (teacher-forced for logits) + model-emitted greedy slot tokens for the field."""
        h, logits_k = self.write_encode(facts)
        key_tgt = facts[:, 1]
        val_tgt = facts[:, 2]
        h2_tf = self.write_cell(self.embed(key_tgt), h)
        logits_v_tf = self.write_head(h2_tf)
        write_ce = 0.5 * (F.cross_entropy(logits_k, key_tgt) +
                          F.cross_entropy(logits_v_tf, val_tgt))
        with torch.no_grad():
            pred_k = torch.argmax(logits_k.detach(), dim=-1).long()
            h2_free = self.write_cell(self.embed(pred_k), h.detach())
            pred_v = torch.argmax(self.write_head(h2_free), dim=-1).long()
            tokens = torch.stack([pred_k, pred_v], dim=1)
            key_acc = float((pred_k == key_tgt).float().mean())
            val_acc = float((pred_v == val_tgt).float().mean())
        return tokens, write_ce, {"write_key_acc": key_acc, "write_value_acc": val_acc}

    @torch.no_grad()
    def write_tokens_greedy(self, facts):
        """Deterministic greedy model-written slot tokens (used for field + replay audit)."""
        h, logits_k = self.write_encode(facts)
        pred_k = torch.argmax(logits_k, dim=-1).long()
        h2 = self.write_cell(self.embed(pred_k), h)
        pred_v = torch.argmax(self.write_head(h2), dim=-1).long()
        return torch.stack([pred_k, pred_v], dim=1)


def make_episode(g, q_per_ep=Q_PER_EP):
    """Synthetic episode: 16 (key,value) facts + q_per_ep query keys (no labels in inputs)."""
    keys = torch.randperm(KEY_POOL, generator=g)[:N_SLOTS] + KEY_LO  # 16 unique keys from 128
    vals = torch.randperm(VAL_N, generator=g) + VAL_LO              # all 16 value tokens
    order = torch.randperm(N_SLOTS, generator=g)
    fact_keys = keys[order]
    fact_vals = vals[order]
    facts = torch.stack([
        torch.full((N_SLOTS,), WRITE_CUE, dtype=torch.long),
        fact_keys, fact_vals], dim=1)
    q_idx = torch.randint(0, N_SLOTS, (q_per_ep,), generator=g)
    q_keys = fact_keys[q_idx]                                   # query input: key token only
    q_targets = (fact_vals[q_idx] - VAL_LO).long()              # CE target index 0..15
    return {"facts": facts, "fact_keys": fact_keys, "fact_vals": fact_vals,
            "q_keys": q_keys, "q_targets": q_targets, "q_idx": q_idx}


def train_seed(seed, steps, eval_ep, q_per_ep=Q_PER_EP, lr=LR,
               lambda_write=LAMBDA_WRITE, verbose=True):
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    m = T2AWriteField()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 11)
    read_hist, write_hist, total_hist, gn_hist = [], [], [], []
    wkey_hist, wval_hist = [], []
    nonfinite = 0
    for step in range(1, steps + 1):
        ep = make_episode(g, q_per_ep)
        model_hash = param_hash(m)
        tokens, write_ce, wstat = m.write_loss_and_tokens(ep["facts"])
        # candidate field is populated ONLY by write-head tokens
        m.write_from_head(tokens, step=step, seed=seed,
                          input_hash=tensor_hash(ep["facts"]),
                          model_hash=model_hash, source="write_head")
        read_losses = []
        for j in range(q_per_ep):
            qin = ep["q_keys"][j:j + 1]          # query phase: key token only; no value/label
            lg = m._op_multi(qin, mem_on=True, use_slots=True)[-1]
            read_losses.append(F.cross_entropy(
                lg[VAL_LO:VAL_LO + VAL_N][None], ep["q_targets"][j:j + 1]))
        read_ce = torch.stack(read_losses).mean()
        loss = read_ce + lambda_write * write_ce
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP))
        opt.step()
        rv, wv, tv = float(read_ce.detach()), float(write_ce.detach()), float(loss.detach())
        read_hist.append(rv); write_hist.append(wv); total_hist.append(tv); gn_hist.append(gn)
        wkey_hist.append(wstat["write_key_acc"]); wval_hist.append(wstat["write_value_acc"])
        if not (math.isfinite(rv) and math.isfinite(wv) and math.isfinite(gn)):
            nonfinite += 1
        if verbose and (step == 1 or step % max(1, steps // 5) == 0 or step == steps):
            print(f"[train] seed {seed} step {step}/{steps} read_ce {rv:.3f} "
                  f"write_ce {wv:.3f} w_key {wkey_hist[-1]:.3f} w_val {wval_hist[-1]:.3f} "
                  f"gnorm {gn:.3f}", flush=True)
    train_s = time.perf_counter() - t0
    ev = evaluate(m, seed, eval_ep, q_per_ep)
    ev.update({
        "seed": seed, "params": sum(p.numel() for p in m.parameters()),
        "steps": steps, "eval_episodes": eval_ep, "queries_per_episode": q_per_ep,
        "train_s": round(train_s, 2),
        "loss": {
            "read_first10_mean": round(sum(read_hist[:10]) / min(10, len(read_hist)), 4),
            "read_last20_mean": round(sum(read_hist[-20:]) / min(20, len(read_hist)), 4),
            "write_first10_mean": round(sum(write_hist[:10]) / min(10, len(write_hist)), 4),
            "write_last20_mean": round(sum(write_hist[-20:]) / min(20, len(write_hist)), 4),
            "total_last20_mean": round(sum(total_hist[-20:]) / min(20, len(total_hist)), 4),
            "grad_norm_last20_mean": round(sum(gn_hist[-20:]) / min(20, len(gn_hist)), 4),
            "grad_norm_max": round(max(gn_hist) if gn_hist else 0.0, 4),
            "nonfinite_steps": int(nonfinite),
        },
    })
    return m, ev


@torch.no_grad()
def evaluate(m, seed, eval_ep, q_per_ep=Q_PER_EP):
    """Frozen eval generator seed+99; same episodes for all controls. No tuning."""
    m.eval()
    g = torch.Generator().manual_seed(seed + 99)
    correct = {name: 0 for name in CONTROLS}
    total = 0
    wkey_hits = wval_hits = wtotal = 0
    replay_match = replay_total = 0
    ledger_match = ledger_total = 0
    query_tokens = query_value_tokens = 0
    eval_hash = hashlib.sha256()
    model_hash_eval = param_hash(m)
    for ep_i in range(eval_ep):
        ep = make_episode(g, q_per_ep)
        facts, fact_keys, fact_vals = ep["facts"], ep["fact_keys"], ep["fact_vals"]
        q_keys, q_targets = ep["q_keys"], ep["q_targets"]
        eval_hash.update(facts.numpy().tobytes())
        eval_hash.update(q_keys.numpy().tobytes())
        eval_hash.update(q_targets.numpy().tobytes())
        # candidate: write head greedy writes the field
        tokens = m.write_tokens_greedy(facts)
        m.write_from_head(tokens, step=-(ep_i + 1), seed=seed,
                          input_hash=tensor_hash(facts),
                          model_hash=model_hash_eval, source="write_head")
        # provenance replay: same model + same facts -> same emitted tokens
        tokens2 = m.write_tokens_greedy(facts)
        replay_match += int((tokens == tokens2).sum())
        replay_total += tokens.numel()
        # ledger/field consistency for this write
        ledger_toks = torch.tensor([e["tokens"] for e in m.ledger[-N_SLOTS:]],
                                   dtype=torch.long)
        if not torch.equal(ledger_toks.reshape(-1), m.field_ids):
            raise AssertionError("T2a audit: ledger tokens do not match field_ids")
        ledger_match += int((ledger_toks == tokens).sum())
        ledger_total += tokens.numel()
        wkey_hits += int((tokens[:, 0] == fact_keys).sum())
        wval_hits += int((tokens[:, 1] == fact_vals).sum())
        wtotal += N_SLOTS
        # query-phase leak scan: query inputs must not contain value tokens
        for qk in q_keys.tolist():
            query_tokens += 1
            if VAL_LO <= int(qk) < VAL_LO + VAL_N:
                query_value_tokens += 1
        # control fields (deterministic per seed+episode)
        field_model = tokens.reshape(-1)
        field_script = torch.stack([fact_keys, fact_vals], dim=1).reshape(-1)
        corrupt = tokens.clone()
        corrupt[:, 1] = torch.roll(corrupt[:, 1], shifts=1, dims=0)
        field_corrupt = corrupt.reshape(-1)
        gen_ctl = torch.Generator().manual_seed(int(seed) * 1000 + ep_i * 17 + 5)
        rnd_keys = torch.randint(KEY_LO, KEY_LO + KEY_POOL, (N_SLOTS,), generator=gen_ctl)
        rnd_vals = torch.randint(VAL_LO, VAL_LO + VAL_N, (N_SLOTS,), generator=gen_ctl)
        field_random = torch.stack([rnd_keys, rnd_vals], dim=1).reshape(-1)
        field_zero = torch.zeros(2 * N_SLOTS, dtype=torch.long)
        specs = [
            ("model_write", None, True, True),      # already written via write_from_head
            ("script_write", field_script, True, True),
            ("no_write", torch.zeros(0, dtype=torch.long), True, True),
            ("random_write", field_random, True, True),
            ("corrupt_write", field_corrupt, True, True),
            ("zero_field", field_zero, True, True),
            ("memoff", field_model, False, False),
        ]
        for name, field, mem_on, use_slots in specs:
            if name != "model_write":
                m.write_control(field, source=name)
            for j in range(q_per_ep):
                lg = m._op_multi(q_keys[j:j + 1], mem_on=mem_on,
                                 use_slots=use_slots)[-1]
                pred = int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]))
                correct[name] += int(pred == int(q_targets[j]))
        total += q_per_ep
    acc = {name: round(correct[name] / max(1, total), 4) for name in CONTROLS}
    audit = {
        "direct_script_writes": int(m._audit_counts.get("direct_script_writes", 0)),
        "candidate_field_from_write_head_only": True,
        "candidate_writes_via_write_head": int(m._audit_counts.get("model_write", 0)),
        "control_writes": {k: int(m._audit_counts.get(k, 0)) for k in CONTROLS
                           if k != "model_write"},
        "eval_replay_match": round(replay_match / max(1, replay_total), 6),
        "eval_ledger_field_match": round(ledger_match / max(1, ledger_total), 6),
        "labels_in_test_input": bool(query_value_tokens > 0),
        "query_tokens_scanned": int(query_tokens),
        "query_value_tokens": int(query_value_tokens),
        "write_token_accuracy_key": round(wkey_hits / max(1, wtotal), 4),
        "write_token_accuracy_value": round(wval_hits / max(1, wtotal), 4),
        "eval_inputs_sha256": eval_hash.hexdigest(),
        "model_hash_eval": model_hash_eval,
        "ledger_entries_total": len(m.ledger),
    }
    return {"accuracy": acc, "eval_queries": int(total), "chance": round(CHANCE, 4),
            "audit": audit}


def summarize(runs):
    if not runs:
        return {}
    out = {}
    for name in CONTROLS:
        vals = [r["accuracy"][name] for r in runs]
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        out[name] = {"mean": round(mean, 4), "std": round(std, 4), "per_seed": vals}
    return out


def prestudy_verdict(runs, summary, audit_all):
    """§4 criteria of t2a_pre_registration.md; only applicable to the full 3-seed pre-study.
    Still NOT a formal T2a gate pass."""
    if len(runs) != 3:
        return {"applicable": False, "met": False,
                "reason": "needs exactly 3 seeds (frozen [20261225, 20261226, 20261227])"}
    mw = summary["model_write"]["mean"]
    sw = summary["script_write"]["mean"]
    ctrl_names = ["no_write", "random_write", "corrupt_write", "zero_field", "memoff"]
    ctrl_max = max(summary[k]["mean"] for k in ("no_write", "random_write",
                                                "zero_field", "memoff"))
    checks = {
        "model_write_each_seed_ge_0.75": all(
            r["accuracy"]["model_write"] >= 0.75 for r in runs),
        "model_write_mean_ge_0.75": mw >= 0.75,
        "controls_le_0.50": all(summary[k]["mean"] <= 0.50 for k in ctrl_names),
        "corrupt_gap_ge_0.20": (mw - summary["corrupt_write"]["mean"]) >= 0.20,
        "ctrl_gap_ge_0.20": (mw - ctrl_max) >= 0.20,
        "script_minus_model_le_0.05": (sw - mw) <= 0.05,
        "all_controls_present": all(
            audit_all["control_writes_sum"].get(k, 0) > 0 for k in ctrl_names),
        "direct_script_writes_zero": audit_all["direct_script_writes"] == 0,
        "candidate_field_from_head": bool(audit_all["candidate_field_from_write_head_only"]),
        "replay_ge_0.999": audit_all["eval_replay_match_min"] >= 0.999,
        "ledger_field_match_ge_0.999": audit_all["eval_ledger_field_match_min"] >= 0.999,
        "no_labels_in_test_input": (not audit_all["labels_in_test_input"]) and
                                   audit_all["query_value_tokens"] == 0,
        "no_nonfinite": all(r["loss"]["nonfinite_steps"] == 0 for r in runs),
    }
    return {"applicable": True, "met": bool(all(checks.values())), "checks": checks,
            "note": "pre-study synthetic criteria only; NOT formal T2a gate pass"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    if args.mode == "smoke":
        seeds = args.seeds or SMOKE_SEEDS
        steps = args.steps or SMOKE_STEPS
        eval_ep = args.eval_episodes or SMOKE_EVAL_EP
        out = args.out or OUT_SMOKE
        smoke = True
    else:
        seeds = args.seeds or FULL_SEEDS
        steps = args.steps or FULL_STEPS
        eval_ep = args.eval_episodes or FULL_EVAL_EP
        out = args.out or OUT_FULL
        smoke = False
    verbose = not args.quiet
    t_all = time.perf_counter()
    runs = []
    for seed in seeds:
        m, ev = train_seed(seed, steps, eval_ep, verbose=verbose)
        runs.append(ev)
        print("SEED", seed, "acc", ev["accuracy"], "audit", {
            k: ev["audit"][k] for k in ("direct_script_writes", "eval_replay_match",
                                        "labels_in_test_input", "write_token_accuracy_key",
                                        "write_token_accuracy_value")}, flush=True)
    summary = summarize(runs)
    audit_all = {
        "direct_script_writes": max(r["audit"]["direct_script_writes"] for r in runs),
        "candidate_field_from_write_head_only": all(
            r["audit"]["candidate_field_from_write_head_only"] for r in runs),
        "eval_replay_match_min": min(r["audit"]["eval_replay_match"] for r in runs),
        "eval_ledger_field_match_min": min(r["audit"]["eval_ledger_field_match"] for r in runs),
        "labels_in_test_input": any(r["audit"]["labels_in_test_input"] for r in runs),
        "query_value_tokens": sum(r["audit"]["query_value_tokens"] for r in runs),
        "control_writes_sum": {k: sum(r["audit"]["control_writes"][k] for r in runs)
                               for k in CONTROLS if k != "model_write"},
        "candidate_writes_via_write_head_sum": sum(
            r["audit"]["candidate_writes_via_write_head"] for r in runs),
        "ledger_entries_total": sum(r["audit"]["ledger_entries_total"] for r in runs),
    }
    res = {
        "status": "smoke_only" if smoke else "full_prereg_run",
        "smoke_only": bool(smoke),
        "gate": "T2a-pre-study-synth (T2A-SynthKV1); NOT formal T2a gate",
        "passed_prereg": False,
        "formal_t2a_pass_claimed": False,
        "gate2c_status": ("not_passed; independent new holdout missing per loop_L5_blocked.md "
                          "(only new_holdout_request.md exists); T2a pre-study accounted separately"),
        "prestudy_criteria_met": (None if smoke else prestudy_verdict(runs, summary, audit_all)),
        "t2b_done": False,
        "t2c_done": False,
        "note": ("T2a synthetic pre-study %s. %s"
                 "NOT a formal T2a gate pass; T2b/T2c not done; formal T2a still locked "
                 "behind Gate2c + same-car/task prereg; no spent sets used; no comments/published."
                 % ("smoke run" if smoke else "full 3-seed pre-study run",
                    "SMOKE ONLY: proves forward/backward, write-head -> field -> query-readback "
                    "plumbing and audit hooks. " if smoke else
                    "See prestudy_criteria_met (synthetic pre-study criteria only). ")),
        "prereg_file": "t2a_pre_registration.md",
        "prereg_sha256": file_sha256(PREREG),
        "pilot_file": "t2a_write_head_pilot.py",
        "pilot_sha256": file_sha256(os.path.abspath(__file__)),
        "task": {
            "name": "T2A-SynthKV1",
            "slots": N_SLOTS, "key_len": KEY_LEN, "queries_per_episode": Q_PER_EP,
            "key_tokens": [KEY_LO, KEY_LO + KEY_POOL - 1],
            "keys_per_episode": "16 distinct sampled from key pool",
            "value_tokens": [VAL_LO, VAL_LO + VAL_N - 1],
            "write_cue_token": WRITE_CUE,
            "chance": round(CHANCE, 4),
            "flow": "fact [WRITE,key,value] -> model hidden -> write_head(+GRUCell) greedy "
                    "tokens -> write_from_head() -> query key only -> full-field reader -> value",
            "data_source": "synthetic generator only; no spent sets (P17/R15/clean32/"
                           "fam_clean11/qa_probe/fresh24/fresh25) read",
        },
        "config": {
            "mode": "smoke" if smoke else "full",
            "seeds": seeds, "steps": steps, "eval_episodes": eval_ep,
            "eval_queries_per_seed": eval_ep * Q_PER_EP,
            "lr": LR, "lambda_write": LAMBDA_WRITE, "grad_clip": GRAD_CLIP,
            "score_scale": SCORE_SCALE,
            "train_seed_rule": "seed+11", "eval_seed_rule": "seed+99",
            "optimizer": "Adam", "device": "cpu",
            "torch": torch.__version__, "torch_threads": int(torch.get_num_threads()),
        },
        "model": {
            "class": "T2AWriteField(FieldDynMultiKey)",
            "params": runs[0]["params"] if runs else None,
            "base_car": "FieldDynMultiKey(key_len=1, score_scale=4.0) + write_head + write_cell",
            "shared_files_modified": False,
        },
        "runs": runs,
        "summary": summary,
        "audit": audit_all,
        "caveats": [
            "Smoke only: tiny steps/eval; numbers cannot be used as a pass or a performance claim." if smoke
            else "Full pre-registered pre-study run; still not a formal T2a gate pass (Gate2c/task same-car rule unresolved).",
            "Synthetic task only; not a real-textbook task; not Gate 2c.",
            "Explicit write-stage cue token 250 is by T2a design; T2b removes cues and T2c is not implemented.",
            "Script writes only data/loss; candidate field is written only by write-head greedy tokens (audited).",
        ],
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("WROTE", out, "elapsed_s", res["elapsed_s"], "status", res["status"], flush=True)
    print("SUMMARY", json.dumps({k: v["mean"] for k, v in summary.items()},
                                ensure_ascii=False), flush=True)
    print("AUDIT", json.dumps(audit_all, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
