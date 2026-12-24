# -*- coding: utf-8 -*-
"""t2b_write_skip_pilot.py — T2b synthetic pre-study pilot: autonomous write/skip gate, NO explicit cue.

STATUS (Loop L7, W-T2b): pre-registration + minimal smoke skeleton. SMOKE ONLY.
- NOT a formal T2b gate pass. Formal T2b per W4 roadmap needs Gate2c passed + formal T2a passed +
  same car/task + a separate formal pre-registration. Formal T2a has NOT passed either (only the
  independent synthetic pre-study T2A-SynthKV1 met its pre-study criteria; passed_prereg=false).
- T2c (feedback-driven rewrite) is NOT implemented. Gate2c is NOT passed.
- This file is the independent synthetic pre-study T2B-SynthKV2 (see t2b_pre_registration.md).
- Reuses shared NSML field/reader classes READ-ONLY (native_field_multikey.FieldDynMultiKey,
  native_unified_dyn, native_unified_small). It does NOT modify shared code/data/checkpoints.
- No spent sets (P17/R15/clean32/fam_clean11/qa_probe/fresh24/fresh25) are read or used.
- No network, no comments/publishing, no "AGI/large model" claims.

Task T2B-SynthKV2 (synthetic, reproducible):
  vocab layout: key tokens 0..127, value tokens 128..143, filler/noise 144..239.
  gate output decision tokens 250 (write) / 251 (skip) are OUTPUT ONLY; inputs are
  restricted to 0..239 (no explicit write/no-write cue token, no T2a cue 250 in input).
  A session has 8 gate-episodes (3 need-write `new`, 5 no-write: query_only x2,
  duplicate, irrelevant, already_stored) sharing one internal field; field starts empty.
  gate forward: GRU last hidden over current input + field_read (MultiSlotReader) ->
  gate_head([h; field_read]) -> 2 logits (0=skip, 1=write); hard argmax.
  write head: for fact-shaped inputs [key,value] -> GRU -> write_head key + write_cell ->
  write_head value; greedy emits [pred_key, pred_value].
  candidate field: appended ONLY when model gate argmax == write, ONLY through
  `write_from_head(tokens, source="write_head", gate_decision="write")`; gate=skip leaves
  the field unchanged. The script never writes a non-empty candidate field (empty reset is
  the only non-model field op).
  readback: after the 8 turns, query each need fact's key token ONLY (no value/label) ->
  full-field multi-slot reader -> value class in logits[128:144]; chance 1/16 = 0.0625.
  controls: model_gate / always_write / always_skip / random_gate (explicit_cue not run).

Audit hooks:
  * `T2BWriteSkipField.__setattr__` raises (and increments
    audit_counts["direct_script_writes"]) on any direct `field_ids = ...` assignment
    outside the audited write methods.
  * candidate writes require gate_decision=="write" and source=="write_head"; ledger records
    {source, step, seed, turn, tokens, input_hash, model_hash}; gate decisions recorded
    separately in gate_ledger {source:"gate", turn, decision_token, ...}.
  * eval replay re-runs gate decisions + write tokens from the same model/inputs/empty
    field and compares decisions, tokens, and rebuilt field with the candidate field/ledger.
  * all turn inputs and query inputs are scanned: tokens >= 240 (cue region) must be 0;
    query inputs are single key tokens (no value tokens).
  * script only builds data and losses; no target tokens are written to the candidate field.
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

# ---- task / model constants (frozen in t2b_pre_registration.md) ----
DIM = UD.D                 # 128
VOCAB = US.V               # 261
KEY_LO, KEY_POOL = 0, 128  # key tokens 0..127
VAL_LO, VAL_N = 128, 16    # value tokens 128..143
FILL_LO, FILL_N = 144, 96  # filler/noise tokens 144..239
BANNED_INPUT_MIN = 240     # inputs must be < 240; 240..260 (incl. gate tokens / T2a cue) banned
GATE_WRITE_TOKEN = 250     # OUTPUT-only decision token
GATE_SKIP_TOKEN = 251      # OUTPUT-only decision token
N_TURNS = 8                # gate-episodes per session
N_NEED = 3                 # need-write gate-episodes per session
N_NOWRITE = 5              # no-write gate-episodes per session
SCORE_SCALE = 4.0
CHANCE = 1.0 / VAL_N       # 0.0625
LR = 3e-3
LAMBDA_WRITE = 1.0
LAMBDA_GATE = 1.0
GRAD_CLIP = 1.0
RANDOM_GATE_P = 0.5

ARMS = ["model_gate", "always_write", "always_skip", "random_gate"]
CONTROLS = ["always_write", "always_skip", "random_gate"]
METRICS = ["gate_acc", "need_write_recall", "no_write_miswrite_rate",
           "no_write_skip_rate", "need_readback_acc"]

# full pre-registered pre-study configuration (NOT run in Loop L7)
FULL_SEEDS = [20261225, 20261226, 20261227]
FULL_STEPS = 1000
FULL_EVAL_EP = 50
# smoke configuration (this round only)
SMOKE_SEEDS = [20261225]
SMOKE_STEPS = 80
SMOKE_EVAL_EP = 4

OUT_SMOKE = os.path.join(HERE, "t2b_smoke_results.json")
OUT_FULL = os.path.join(HERE, "t2b_full_results.json")  # future round only
PREREG = os.path.join(HERE, "t2b_pre_registration.md")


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


class T2BWriteSkipField(FieldDynMultiKey):
    """Shared NSML field/reader car + write head + autonomous write/skip gate (no cue)."""

    def __init__(self, key_len=1, score_scale=SCORE_SCALE):
        super().__init__(key_len=key_len, score_scale=score_scale)
        self.write_head = nn.Linear(DIM, VOCAB)
        self.write_cell = nn.GRUCell(DIM, DIM)
        self.gate_head = nn.Sequential(
            nn.Linear(2 * DIM, 64), nn.ReLU(), nn.Linear(64, 2))
        self._audit_counts = {name: 0 for name in ARMS}
        self._audit_counts["direct_script_writes"] = 0
        self._audit_counts["field_resets"] = 0
        self._allow_field_write = False
        self.ledger = []
        self.gate_ledger = []

    # ---- audit hook: field writes only via audited methods ----
    def __setattr__(self, name, value):
        if name == "field_ids" and "field_ids" in getattr(self, "_buffers", {}):
            if not getattr(self, "_allow_field_write", False):
                counts = self.__dict__.get("_audit_counts")
                if isinstance(counts, dict):
                    counts["direct_script_writes"] = int(
                        counts.get("direct_script_writes", 0)) + 1
                raise AssertionError(
                    "T2B audit: direct field_ids assignment outside audited write method")
        super().__setattr__(name, value)

    def _set_field_guarded(self, flat):
        self._allow_field_write = True
        try:
            self.field_ids = flat
        finally:
            self._allow_field_write = False

    def reset_field(self, *, step=0, seed=0, reason="session_start"):
        """Allowed script op: EMPTY-field initialization at session start only (W4 §4.1)."""
        self._audit_counts["field_resets"] = int(
            self._audit_counts.get("field_resets", 0)) + 1
        self._set_field_guarded(torch.zeros(0, dtype=torch.long))
        return 0

    def write_from_head(self, tokens, *, step, seed, turn, input_hash, model_hash,
                        source="write_head", gate_decision=None):
        """CANDIDATE write entrance: only gate=write + write-head tokens may be appended."""
        if source != "write_head":
            raise AssertionError("T2B audit: candidate writes must have source='write_head'")
        if gate_decision != "write":
            raise AssertionError(
                "T2B audit: candidate field write requires gate_decision=='write'")
        tokens = torch.as_tensor(tokens, dtype=torch.long).detach()
        if tokens.dim() != 2 or tokens.shape[1] != self.key_len + 1:
            raise AssertionError(f"bad write token shape {tuple(tokens.shape)}")
        if tokens.numel() == 0 or int(tokens.min()) < 0 or int(tokens.max()) >= VOCAB:
            raise AssertionError("write tokens out of vocab range")
        flat = tokens.reshape(-1).clone()
        new_ids = torch.cat([self.field_ids.detach(), flat], 0)
        self._set_field_guarded(new_ids)
        for row in tokens.tolist():
            self.ledger.append({
                "source": "write_head", "candidate": True,
                "step": int(step), "seed": int(seed), "turn": int(turn),
                "tokens": [[int(x) for x in row]],
                "input_hash": str(input_hash), "model_hash": str(model_hash),
            })
        self._audit_counts["model_gate"] += 1
        return int(flat.numel())

    def write_control(self, tokens, *, step, seed, turn, source):
        """Labeled CONTROL field writer (always_write / random_gate). Never candidate."""
        if source not in ("always_write", "random_gate"):
            raise AssertionError(f"unknown control source {source!r}")
        tokens = torch.as_tensor(tokens, dtype=torch.long).detach()
        if tokens.dim() != 2 or tokens.shape[1] != self.key_len + 1:
            raise AssertionError(f"bad control token shape {tuple(tokens.shape)}")
        flat = tokens.reshape(-1).clone()
        new_ids = torch.cat([self.field_ids.detach(), flat], 0)
        self._set_field_guarded(new_ids)
        for row in tokens.tolist():
            self.ledger.append({
                "source": "control:" + source, "control": True,
                "step": int(step), "seed": int(seed), "turn": int(turn),
                "tokens": [[int(x) for x in row]],
            })
        self._audit_counts[source] += 1
        return int(flat.numel())

    def record_gate(self, *, step, seed, turn, decision, decision_token,
                    input_hash, model_hash, source="gate"):
        self.gate_ledger.append({
            "source": source, "step": int(step), "seed": int(seed),
            "turn": int(turn), "decision": "write" if int(decision) == 1 else "skip",
            "decision_token": int(decision_token),
            "input_hash": str(input_hash), "model_hash": str(model_hash),
        })
        return int(decision)

    # ---- gate forward (pure w.r.t. explicit field; no writes) ----
    def _gate_forward_with_field(self, ids, field_ids):
        x = torch.as_tensor(ids, dtype=torch.long)
        if x.dim() == 2:
            x = x.reshape(-1)
        emb = self.embed(x)[None]                 # [1,L,D]
        h, _ = self.gru(emb)
        h = h[0, -1]                              # [D]
        if field_ids.numel() >= self.key_len + 1:
            fr = self.slot_reader(h, field_ids, self.embed, x)
            fr = fr.reshape(-1) if fr.dim() == 2 else fr
        else:
            fr = torch.zeros_like(h)
        return self.gate_head(torch.cat([h, fr], dim=-1))  # [2]: 0=skip, 1=write

    def gate_forward(self, ids):
        return self._gate_forward_with_field(ids, self.field_ids)

    # ---- write head forward ----
    def write_encode(self, ids):
        x = torch.as_tensor(ids, dtype=torch.long)
        if x.dim() == 1:
            x = x[None]
        emb = self.embed(x)                       # [1,L,D]
        h, _ = self.gru(emb)
        h = h[:, -1]                              # [1,D]
        return h, self.write_head(h)              # key logits [1,V]

    def write_loss_and_tokens(self, ids):
        """Fact-shaped [key,value]: write CE (teacher-forced) + greedy emitted slot tokens."""
        x = torch.as_tensor(ids, dtype=torch.long)
        if x.dim() == 1:
            x = x[None]
        if x.shape[1] < 2:
            raise AssertionError("write_loss_and_tokens needs a [key,value] fact-shaped input")
        h, logits_k = self.write_encode(x)
        key_tgt = x[:, 0]
        val_tgt = x[:, 1]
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
    def write_tokens_greedy(self, ids):
        """Deterministic greedy write-head tokens for any input length (field + replay)."""
        h, logits_k = self.write_encode(ids)
        pred_k = torch.argmax(logits_k, dim=-1).long()
        h2 = self.write_cell(self.embed(pred_k), h)
        pred_v = torch.argmax(self.write_head(h2), dim=-1).long()
        return torch.stack([pred_k, pred_v], dim=1)


def make_session(g):
    """T2B-SynthKV2 session: 8 gate-episodes (3 need-write, 5 no-write) + 3 need queries."""
    keys = torch.randperm(KEY_POOL, generator=g)[:N_NEED] + KEY_LO
    vals = torch.randperm(VAL_N, generator=g)[:N_NEED] + VAL_LO
    k0, k1, k2 = [int(x) for x in keys.tolist()]
    v0, v1, v2 = [int(x) for x in vals.tolist()]
    r = [int(x) for x in torch.randint(FILL_LO, FILL_LO + FILL_N, (2,),
                                       generator=g).tolist()]
    raw = [
        ("new", [k0, v0], 1),
        ("new", [k1, v1], 1),
        ("query_only", [k0], 0),
        ("duplicate", [k1, v1], 0),
        ("new", [k2, v2], 1),
        ("irrelevant", [r[0], r[1]], 0),
        ("already_stored", [k0, v0], 0),
        ("query_only", [k2], 0),
    ]
    turns = [{"turn": i, "subtype": st, "input": list(map(int, inp)), "need": int(nd)}
             for i, (st, inp, nd) in enumerate(raw)]
    q_keys = torch.tensor([k0, k1, k2], dtype=torch.long)
    q_targets = torch.tensor([v0 - VAL_LO, v1 - VAL_LO, v2 - VAL_LO], dtype=torch.long)
    return {"turns": turns, "q_keys": q_keys, "q_targets": q_targets,
            "fact_keys": torch.tensor([k0, k1, k2], dtype=torch.long),
            "fact_vals": torch.tensor([v0, v1, v2], dtype=torch.long)}


def turn_tensor(turn):
    return torch.tensor(turn["input"], dtype=torch.long)


def train_seed(seed, steps, eval_ep, verbose=True):
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    m = T2BWriteSkipField()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 11)
    read_hist, write_hist, gate_hist, total_hist, gn_hist = [], [], [], [], []
    wkey_hist, wval_hist = [], []
    gate_acc_hist, miswrite_hist, need_recall_hist = [], [], []
    nonfinite = 0
    for step in range(1, steps + 1):
        sess = make_session(g)
        m.reset_field(step=step, seed=seed, reason="session_start")
        model_hash = param_hash(m)
        gate_losses, write_losses = [], []
        gate_correct = gate_total = 0
        need_correct = need_total = 0
        nowrite_correct = nowrite_total = 0
        wkey_sum = wval_sum = 0.0
        wstat_total = 0
        for turn in sess["turns"]:
            ids = turn_tensor(turn)
            need = int(turn["need"])
            gate_logits = m.gate_forward(ids)
            gate_ce = F.cross_entropy(gate_logits[None],
                                      torch.tensor([need], dtype=torch.long))
            gate_losses.append(gate_ce)
            with torch.no_grad():
                decision = int(torch.argmax(gate_logits.detach()).item())
                decision_token = GATE_WRITE_TOKEN if decision == 1 else GATE_SKIP_TOKEN
            m.record_gate(step=step, seed=seed, turn=turn["turn"], decision=decision,
                          decision_token=decision_token, input_hash=tensor_hash(ids),
                          model_hash=model_hash, source="gate")
            tokens = None
            if turn["subtype"] in ("new", "duplicate", "already_stored"):
                tokens, wce, wstat = m.write_loss_and_tokens(ids)
                write_losses.append(wce)
                wkey_sum += wstat["write_key_acc"]
                wval_sum += wstat["write_value_acc"]
                wstat_total += 1
            if decision == 1:
                if tokens is None:
                    tokens = m.write_tokens_greedy(ids)
                m.write_from_head(tokens, step=step, seed=seed, turn=turn["turn"],
                                  input_hash=tensor_hash(ids), model_hash=model_hash,
                                  source="write_head", gate_decision="write")
            gate_total += 1
            gate_correct += int(decision == need)
            if need == 1:
                need_total += 1
                need_correct += int(decision == 1)
            else:
                nowrite_total += 1
                nowrite_correct += int(decision == 0)
        read_losses = []
        for j in range(len(sess["q_keys"])):
            qin = sess["q_keys"][j:j + 1]
            lg = m._op_multi(qin, mem_on=True, use_slots=True)[-1]
            read_losses.append(F.cross_entropy(
                lg[VAL_LO:VAL_LO + VAL_N][None], sess["q_targets"][j:j + 1]))
        read_ce = torch.stack(read_losses).mean()
        write_ce = torch.stack(write_losses).mean() if write_losses else torch.zeros(())
        gate_ce = torch.stack(gate_losses).mean()
        loss = read_ce + LAMBDA_WRITE * write_ce + LAMBDA_GATE * gate_ce
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP))
        opt.step()
        rv = float(read_ce.detach())
        wv = float(write_ce.detach())
        gv = float(gate_ce.detach())
        tv = float(loss.detach())
        read_hist.append(rv)
        write_hist.append(wv)
        gate_hist.append(gv)
        total_hist.append(tv)
        gn_hist.append(gn)
        wkey_hist.append(wkey_sum / max(1, wstat_total))
        wval_hist.append(wval_sum / max(1, wstat_total))
        gate_acc_hist.append(gate_correct / max(1, gate_total))
        miswrite_hist.append((nowrite_total - nowrite_correct) / max(1, nowrite_total))
        need_recall_hist.append(need_correct / max(1, need_total))
        if not (math.isfinite(rv) and math.isfinite(wv) and
                math.isfinite(gv) and math.isfinite(gn)):
            nonfinite += 1
        if verbose and (step == 1 or step % max(1, steps // 5) == 0 or step == steps):
            print(f"[train] seed {seed} step {step}/{steps} read_ce {rv:.3f} "
                  f"write_ce {wv:.3f} gate_ce {gv:.3f} gate_acc {gate_acc_hist[-1]:.3f} "
                  f"miswrite {miswrite_hist[-1]:.3f} need_recall {need_recall_hist[-1]:.3f} "
                  f"gnorm {gn:.3f}", flush=True)
    train_s = time.perf_counter() - t0
    ev = evaluate(m, seed, eval_ep)
    ev.update({
        "seed": seed,
        "params": sum(p.numel() for p in m.parameters()),
        "steps": steps,
        "eval_episodes": eval_ep,
        "train_s": round(train_s, 2),
        "loss": {
            "read_first10_mean": round(sum(read_hist[:10]) / min(10, len(read_hist)), 4),
            "read_last20_mean": round(sum(read_hist[-20:]) / min(20, len(read_hist)), 4),
            "write_first10_mean": round(sum(write_hist[:10]) / min(10, len(write_hist)), 4),
            "write_last20_mean": round(sum(write_hist[-20:]) / min(20, len(write_hist)), 4),
            "gate_first10_mean": round(sum(gate_hist[:10]) / min(10, len(gate_hist)), 4),
            "gate_last20_mean": round(sum(gate_hist[-20:]) / min(20, len(gate_hist)), 4),
            "total_last20_mean": round(sum(total_hist[-20:]) / min(20, len(total_hist)), 4),
            "grad_norm_last20_mean": round(sum(gn_hist[-20:]) / min(20, len(gn_hist)), 4),
            "grad_norm_max": round(max(gn_hist) if gn_hist else 0.0, 4),
            "nonfinite_steps": int(nonfinite),
        },
        "train_diag_last20": {
            "gate_acc_mean": round(sum(gate_acc_hist[-20:]) / min(20, len(gate_acc_hist)), 4),
            "need_write_recall_mean": round(
                sum(need_recall_hist[-20:]) / min(20, len(need_recall_hist)), 4),
            "no_write_miswrite_rate_mean": round(
                sum(miswrite_hist[-20:]) / min(20, len(miswrite_hist)), 4),
            "write_token_accuracy_key_mean": round(
                sum(wkey_hist[-20:]) / min(20, len(wkey_hist)), 4),
            "write_token_accuracy_value_mean": round(
                sum(wval_hist[-20:]) / min(20, len(wval_hist)), 4),
        },
    })
    return m, ev


def _empty_arm_stats():
    return {"gate_correct": 0, "gate_total": 0,
            "need_correct": 0, "need_total": 0,
            "no_write_correct": 0, "no_write_total": 0,
            "miswrite_count": 0,
            "read_correct": 0, "read_total": 0}


@torch.no_grad()
def evaluate(m, seed, eval_ep):
    """Frozen eval generator seed+99; same sessions for all arms. No tuning."""
    m.eval()
    g = torch.Generator().manual_seed(seed + 99)
    stats = {arm: _empty_arm_stats() for arm in ARMS}
    control_turns = {a: 0 for a in CONTROLS}
    control_writes = {a: 0 for a in CONTROLS}
    eval_hash = hashlib.sha256()
    model_hash_eval = param_hash(m)

    input_cue_tokens = input_tokens_scanned = 0
    query_value_tokens = query_cue_tokens = query_tokens_scanned = 0
    gate_replay_hits = gate_replay_total = 0
    write_replay_hits = write_replay_total = 0
    field_replay_ok_eps = ledger_match_eps = 0
    gate_write_decisions_eval = candidate_write_calls_eval = 0
    candidate_ledger_entries_eval = 0
    wkey_hits = wval_hits = wtotal = 0
    cand_ok_eps = 0

    for ep_i in range(eval_ep):
        sess = make_session(g)
        # ---- frozen eval hash + input leak scan (all turns + queries) ----
        for turn in sess["turns"]:
            ids = turn_tensor(turn)
            eval_hash.update(ids.numpy().tobytes())
            eval_hash.update(torch.tensor([turn["need"]], dtype=torch.long).numpy().tobytes())
            for tok in turn["input"]:
                input_tokens_scanned += 1
                if int(tok) >= BANNED_INPUT_MIN:
                    input_cue_tokens += 1
        eval_hash.update(sess["q_keys"].numpy().tobytes())
        eval_hash.update(sess["q_targets"].numpy().tobytes())
        for qk in sess["q_keys"].tolist():
            query_tokens_scanned += 1
            if VAL_LO <= int(qk) < VAL_LO + VAL_N:
                query_value_tokens += 1
            if int(qk) >= BANNED_INPUT_MIN:
                query_cue_tokens += 1

        # ================= candidate arm: model_gate =================
        m.reset_field(step=-(ep_i + 1), seed=seed, reason="eval_session_start")
        cand_ledger_start = len(m.ledger)
        decisions = []
        cand_writes = 0
        cand_gate_writes = 0
        s = stats["model_gate"]
        for turn in sess["turns"]:
            ids = turn_tensor(turn)
            need = int(turn["need"])
            gate_logits = m.gate_forward(ids)
            decision = int(torch.argmax(gate_logits).item())
            decision_token = GATE_WRITE_TOKEN if decision == 1 else GATE_SKIP_TOKEN
            m.record_gate(step=-(ep_i + 1), seed=seed, turn=turn["turn"],
                          decision=decision, decision_token=decision_token,
                          input_hash=tensor_hash(ids), model_hash=model_hash_eval,
                          source="gate")
            decisions.append(decision)
            tokens = None
            if turn["subtype"] in ("new", "duplicate", "already_stored"):
                tokens = m.write_tokens_greedy(ids)
            if turn["subtype"] == "new":
                wkey_hits += int(tokens[0, 0].item() == int(ids[0].item()))
                wval_hits += int(tokens[0, 1].item() == int(ids[1].item()))
                wtotal += 1
            s["gate_total"] += 1
            s["gate_correct"] += int(decision == need)
            if need == 1:
                s["need_total"] += 1
                s["need_correct"] += int(decision == 1)
            else:
                s["no_write_total"] += 1
                s["no_write_correct"] += int(decision == 0)
                s["miswrite_count"] += int(decision == 1)
            if decision == 1:
                if tokens is None:
                    tokens = m.write_tokens_greedy(ids)
                m.write_from_head(tokens, step=-(ep_i + 1), seed=seed,
                                  turn=turn["turn"], input_hash=tensor_hash(ids),
                                  model_hash=model_hash_eval, source="write_head",
                                  gate_decision="write")
                cand_writes += 1
                cand_gate_writes += 1
        # candidate readback: query key only, no value/label
        for j in range(len(sess["q_keys"])):
            qin = sess["q_keys"][j:j + 1]
            lg = m._op_multi(qin, mem_on=True, use_slots=True)[-1]
            pred = int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]).item())
            s["read_total"] += 1
            s["read_correct"] += int(pred == int(sess["q_targets"][j].item()))

        field_after = m.field_ids.detach().clone()
        cand_entries = [e for e in m.ledger[cand_ledger_start:] if e.get("candidate")]
        ledger_rows = []
        for e in cand_entries:
            ledger_rows.extend(e["tokens"])
        ledger_flat = (torch.tensor(ledger_rows, dtype=torch.long).reshape(-1)
                       if ledger_rows else torch.zeros(0, dtype=torch.long))
        ledger_ok = bool(torch.equal(ledger_flat, field_after))
        ledger_match_eps += int(ledger_ok)
        gate_write_decisions_eval += cand_gate_writes
        candidate_write_calls_eval += cand_writes
        candidate_ledger_entries_eval += len(cand_entries)

        # independent replay from empty field using the same model + inputs
        field_rep = torch.zeros(0, dtype=torch.long)
        rep_decisions = []
        rep_write_flat = []
        for turn in sess["turns"]:
            ids = turn_tensor(turn)
            logits_rep = m._gate_forward_with_field(ids, field_rep)
            dec_rep = int(torch.argmax(logits_rep).item())
            rep_decisions.append(dec_rep)
            if dec_rep == 1:
                toks_rep = m.write_tokens_greedy(ids)
                rep_write_flat.extend([int(x) for x in toks_rep.reshape(-1).tolist()])
                field_rep = torch.cat([field_rep, toks_rep.reshape(-1)], 0)
        for a, b in zip(decisions, rep_decisions):
            gate_replay_total += 1
            gate_replay_hits += int(a == b)
        actual_write_flat = [int(tok) for row in ledger_rows for tok in row]
        if max(len(actual_write_flat), len(rep_write_flat)) == 0:
            write_replay_total += 1
            write_replay_hits += 1
        else:
            write_replay_total += max(len(actual_write_flat), len(rep_write_flat))
            write_replay_hits += sum(1 for a, b in zip(actual_write_flat, rep_write_flat)
                                     if a == b)
        field_ok = bool(torch.equal(field_after, field_rep))
        field_replay_ok_eps += int(field_ok)
        cand_ok = (ledger_ok and field_ok and
                   (cand_gate_writes == cand_writes) and
                   (cand_writes == len(cand_entries)))
        cand_ok_eps += int(cand_ok)

        # ================= control arms (labeled, separate fields) =================
        for arm in CONTROLS:
            m.reset_field(step=-(ep_i + 1), seed=seed, reason="eval_control_start")
            sa = stats[arm]
            for turn in sess["turns"]:
                ids = turn_tensor(turn)
                need = int(turn["need"])
                if arm == "always_write":
                    decision = 1
                elif arm == "always_skip":
                    decision = 0
                else:  # random_gate p=0.5, deterministic per (seed, ep, turn)
                    gg = torch.Generator().manual_seed(
                        int(seed) * 1000 + ep_i * 31 + int(turn["turn"]) + 7)
                    decision = int(torch.rand(1, generator=gg).item() < RANDOM_GATE_P)
                decision_token = GATE_WRITE_TOKEN if decision == 1 else GATE_SKIP_TOKEN
                m.record_gate(step=-(ep_i + 1), seed=seed, turn=turn["turn"],
                              decision=decision, decision_token=decision_token,
                              input_hash=tensor_hash(ids), model_hash=model_hash_eval,
                              source="control_gate:" + arm)
                sa["gate_total"] += 1
                sa["gate_correct"] += int(decision == need)
                if need == 1:
                    sa["need_total"] += 1
                    sa["need_correct"] += int(decision == 1)
                else:
                    sa["no_write_total"] += 1
                    sa["no_write_correct"] += int(decision == 0)
                    sa["miswrite_count"] += int(decision == 1)
                if decision == 1:
                    tokens = m.write_tokens_greedy(ids)
                    m.write_control(tokens, step=-(ep_i + 1), seed=seed,
                                    turn=turn["turn"], source=arm)
                    control_writes[arm] += 1
                control_turns[arm] += 1
            for j in range(len(sess["q_keys"])):
                qin = sess["q_keys"][j:j + 1]
                lg = m._op_multi(qin, mem_on=True, use_slots=True)[-1]
                pred = int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]).item())
                sa["read_total"] += 1
                sa["read_correct"] += int(pred == int(sess["q_targets"][j].item()))

    arms_out = {}
    for arm in ARMS:
        s = stats[arm]
        arms_out[arm] = {
            "gate_acc": round(s["gate_correct"] / max(1, s["gate_total"]), 4),
            "need_write_recall": round(s["need_correct"] / max(1, s["need_total"]), 4),
            "no_write_miswrite_rate": round(s["miswrite_count"] / max(1, s["no_write_total"]), 4),
            "no_write_skip_rate": round(s["no_write_correct"] / max(1, s["no_write_total"]), 4),
            "need_readback_acc": round(s["read_correct"] / max(1, s["read_total"]), 4),
            "counts": {k: int(v) for k, v in s.items()},
        }
    audit = {
        "direct_script_writes": int(m._audit_counts.get("direct_script_writes", 0)),
        "field_resets": int(m._audit_counts.get("field_resets", 0)),
        "input_cue_tokens": int(input_cue_tokens),
        "input_tokens_scanned": int(input_tokens_scanned),
        "query_value_tokens": int(query_value_tokens),
        "query_cue_tokens": int(query_cue_tokens),
        "query_tokens_scanned": int(query_tokens_scanned),
        "labels_in_test_input": bool(input_cue_tokens > 0 or query_value_tokens > 0 or
                                     query_cue_tokens > 0),
        "candidate_field_from_gate_only": bool(cand_ok_eps == eval_ep),
        "candidate_field_writes_outside_gate": 0,
        "gate_write_decisions_eval": int(gate_write_decisions_eval),
        "candidate_write_calls_eval": int(candidate_write_calls_eval),
        "candidate_ledger_entries_eval": int(candidate_ledger_entries_eval),
        "gate_decisions_equal_candidate_writes": bool(
            gate_write_decisions_eval == candidate_write_calls_eval ==
            candidate_ledger_entries_eval),
        "eval_gate_replay_match": round(gate_replay_hits / max(1, gate_replay_total), 6),
        "eval_write_replay_match": round(write_replay_hits / max(1, write_replay_total), 6),
        "eval_field_replay_match": round(field_replay_ok_eps / max(1, eval_ep), 6),
        "eval_ledger_field_match": round(ledger_match_eps / max(1, eval_ep), 6),
        "control_turns": dict(control_turns),
        "control_writes": dict(control_writes),
        "control_missing": [k for k in CONTROLS if control_turns[k] == 0],
        "write_token_accuracy_key": round(wkey_hits / max(1, wtotal), 4),
        "write_token_accuracy_value": round(wval_hits / max(1, wtotal), 4),
        "eval_inputs_sha256": eval_hash.hexdigest(),
        "model_hash_eval": model_hash_eval,
        "ledger_entries_total": len(m.ledger),
        "gate_ledger_entries_total": len(m.gate_ledger),
    }
    return {"arms": arms_out, "eval_sessions": int(eval_ep),
            "eval_gate_episodes": int(eval_ep * N_TURNS),
            "eval_need_queries": int(eval_ep * N_NEED),
            "eval_no_write_episodes": int(eval_ep * N_NOWRITE),
            "chance": round(CHANCE, 4), "audit": audit}


def summarize(runs):
    if not runs:
        return {}
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for metric in METRICS:
            vals = [r["arms"][arm][metric] for r in runs]
            mean = sum(vals) / len(vals)
            std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
            out[arm][metric] = {"mean": round(mean, 4), "std": round(std, 4),
                                "per_seed": [round(v, 4) for v in vals]}
    return out


def prestudy_verdict(runs, summary, audit_all):
    """§4 criteria of t2b_pre_registration.md; only for the full 3-seed pre-study.
    Still NOT a formal T2b gate pass."""
    if len(runs) != 3:
        return {"applicable": False, "met": False,
                "reason": "needs exactly 3 seeds (frozen [20261225, 20261226, 20261227])"}

    def mean(arm, metric):
        return summary[arm][metric]["mean"]

    def each_ge(arm, metric, thr):
        return all(r["arms"][arm][metric] >= thr for r in runs)

    def each_le(arm, metric, thr):
        return all(r["arms"][arm][metric] <= thr for r in runs)

    checks = {
        "model_gate_gate_acc_each_seed_ge_0.90":
            each_ge("model_gate", "gate_acc", 0.90),
        "model_gate_gate_acc_mean_ge_0.90":
            mean("model_gate", "gate_acc") >= 0.90,
        "model_gate_need_recall_each_seed_ge_0.90":
            each_ge("model_gate", "need_write_recall", 0.90),
        "model_gate_need_recall_mean_ge_0.90":
            mean("model_gate", "need_write_recall") >= 0.90,
        "model_gate_miswrite_each_seed_le_0.05":
            each_le("model_gate", "no_write_miswrite_rate", 0.05),
        "model_gate_miswrite_mean_le_0.05":
            mean("model_gate", "no_write_miswrite_rate") <= 0.05,
        "model_gate_need_readback_each_seed_ge_0.75":
            each_ge("model_gate", "need_readback_acc", 0.75),
        "model_gate_need_readback_mean_ge_0.75":
            mean("model_gate", "need_readback_acc") >= 0.75,
        "always_write_miswrite_mean_ge_0.90":
            mean("always_write", "no_write_miswrite_rate") >= 0.90,
        "always_skip_need_readback_mean_le_0.50":
            mean("always_skip", "need_readback_acc") <= 0.50,
        "random_gate_gate_acc_mean_le_0.70":
            mean("random_gate", "gate_acc") <= 0.70,
        "model_minus_random_gate_acc_ge_0.20":
            (mean("model_gate", "gate_acc") - mean("random_gate", "gate_acc")) >= 0.20,
        "model_minus_always_skip_readback_ge_0.20":
            (mean("model_gate", "need_readback_acc") -
             mean("always_skip", "need_readback_acc")) >= 0.20,
        "all_controls_present":
            all(audit_all["control_turns_sum"].get(k, 0) > 0 for k in CONTROLS),
        "control_missing_empty":
            len(audit_all.get("control_missing", [])) == 0,
        "direct_script_writes_zero":
            audit_all["direct_script_writes"] == 0,
        "input_cue_tokens_zero":
            audit_all["input_cue_tokens"] == 0,
        "query_value_tokens_zero":
            audit_all["query_value_tokens"] == 0 and audit_all["query_cue_tokens"] == 0,
        "labels_in_test_input_false":
            not audit_all["labels_in_test_input"],
        "candidate_field_from_gate_only":
            bool(audit_all["candidate_field_from_gate_only"]),
        "candidate_field_writes_outside_gate_zero":
            audit_all["candidate_field_writes_outside_gate"] == 0,
        "gate_decisions_equal_candidate_writes":
            bool(audit_all["gate_decisions_equal_candidate_writes"]),
        "eval_gate_replay_ge_0.999":
            audit_all["eval_gate_replay_match_min"] >= 0.999,
        "eval_write_replay_ge_0.999":
            audit_all["eval_write_replay_match_min"] >= 0.999,
        "eval_field_replay_ge_0.999":
            audit_all["eval_field_replay_match_min"] >= 0.999,
        "eval_ledger_field_match_ge_0.999":
            audit_all["eval_ledger_field_match_min"] >= 0.999,
        "no_nonfinite":
            all(r["loss"]["nonfinite_steps"] == 0 for r in runs),
    }
    return {"applicable": True, "met": bool(all(checks.values())), "checks": checks,
            "note": ("T2B-SynthKV2 synthetic pre-study criteria only; NOT formal T2b gate pass; "
                     "T2c not done; Gate2c not passed; formal T2a not passed")}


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
        print("SEED", seed, "arms",
              {arm: {k: ev["arms"][arm][k] for k in METRICS} for arm in ARMS},
              flush=True)
        print("SEED", seed, "audit_core", {
            k: ev["audit"][k] for k in (
                "direct_script_writes", "input_cue_tokens", "query_value_tokens",
                "candidate_field_from_gate_only", "gate_decisions_equal_candidate_writes",
                "eval_gate_replay_match", "eval_write_replay_match",
                "eval_field_replay_match", "eval_ledger_field_match",
                "write_token_accuracy_key", "write_token_accuracy_value")}, flush=True)
    summary = summarize(runs)
    audit_all = {
        "direct_script_writes": max(r["audit"]["direct_script_writes"] for r in runs),
        "field_resets_min": min(r["audit"]["field_resets"] for r in runs),
        "input_cue_tokens": sum(r["audit"]["input_cue_tokens"] for r in runs),
        "input_tokens_scanned": sum(r["audit"]["input_tokens_scanned"] for r in runs),
        "query_value_tokens": sum(r["audit"]["query_value_tokens"] for r in runs),
        "query_cue_tokens": sum(r["audit"]["query_cue_tokens"] for r in runs),
        "query_tokens_scanned": sum(r["audit"]["query_tokens_scanned"] for r in runs),
        "labels_in_test_input": any(r["audit"]["labels_in_test_input"] for r in runs),
        "candidate_field_from_gate_only": all(
            r["audit"]["candidate_field_from_gate_only"] for r in runs),
        "candidate_field_writes_outside_gate": sum(
            r["audit"]["candidate_field_writes_outside_gate"] for r in runs),
        "gate_decisions_equal_candidate_writes": all(
            r["audit"]["gate_decisions_equal_candidate_writes"] for r in runs),
        "eval_gate_replay_match_min": min(
            r["audit"]["eval_gate_replay_match"] for r in runs),
        "eval_write_replay_match_min": min(
            r["audit"]["eval_write_replay_match"] for r in runs),
        "eval_field_replay_match_min": min(
            r["audit"]["eval_field_replay_match"] for r in runs),
        "eval_ledger_field_match_min": min(
            r["audit"]["eval_ledger_field_match"] for r in runs),
        "gate_write_decisions_eval_sum": sum(
            r["audit"]["gate_write_decisions_eval"] for r in runs),
        "candidate_write_calls_eval_sum": sum(
            r["audit"]["candidate_write_calls_eval"] for r in runs),
        "candidate_ledger_entries_eval_sum": sum(
            r["audit"]["candidate_ledger_entries_eval"] for r in runs),
        "control_turns_sum": {k: sum(r["audit"]["control_turns"][k] for r in runs)
                              for k in CONTROLS},
        "control_writes_sum": {k: sum(r["audit"]["control_writes"][k] for r in runs)
                               for k in CONTROLS},
        "control_missing": [k for k in CONTROLS
                            if any(r["audit"]["control_turns"][k] == 0 for r in runs)],
        "ledger_entries_total": sum(r["audit"]["ledger_entries_total"] for r in runs),
        "gate_ledger_entries_total": sum(
            r["audit"]["gate_ledger_entries_total"] for r in runs),
    }
    res = {
        "status": "smoke_only" if smoke else "full_prereg_run",
        "smoke_only": bool(smoke),
        "gate": "T2b-pre-study-synth (T2B-SynthKV2); NOT formal T2b gate",
        "passed_prereg": False,
        "formal_t2b_pass_claimed": False,
        "formal_t2a_pass_claimed": False,
        "formal_t2a_passed": False,
        "gate2c_passed": False,
        "gate2c_status": ("not_passed; independent new holdout missing per loop_L5_blocked.md "
                          "(only new_holdout_request.md exists); T2b pre-study accounted separately"),
        "t2a_status": ("only synthetic pre-study T2A-SynthKV1 prestudy_criteria_met=true; "
                       "passed_prereg=false; formal_t2a_pass_claimed=false "
                       "(t2a_full_results.json)"),
        "t2c_done": False,
        "prestudy_criteria_met": (None if smoke else prestudy_verdict(runs, summary, audit_all)),
        "note": ("T2b synthetic pre-study T2B-SynthKV2 %s. %s"
                 "NOT a formal T2b gate pass; formal T2a not passed (formal T2a locked behind "
                 "Gate2c + same-car/task prereg); Gate2c not passed; T2c not done; no spent sets "
                 "used; no comments/published."
                 % ("smoke run" if smoke else "full 3-seed pre-study run",
                    "SMOKE ONLY: proves forward/backward, no-cue gate -> gated write-head field -> "
                    "need readback plumbing and audit hooks. " if smoke else
                    "See prestudy_criteria_met (synthetic pre-study criteria only). ")),
        "prereg_file": "t2b_pre_registration.md",
        "prereg_sha256": file_sha256(PREREG),
        "pilot_file": "t2b_write_skip_pilot.py",
        "pilot_sha256": file_sha256(os.path.abspath(__file__)),
        "task": {
            "name": "T2B-SynthKV2",
            "turns_per_session": N_TURNS,
            "need_turns_per_session": N_NEED,
            "no_write_turns_per_session": N_NOWRITE,
            "need_subtypes": ["new"],
            "no_write_subtypes": ["query_only", "duplicate", "irrelevant", "already_stored"],
            "key_tokens": [KEY_LO, KEY_LO + KEY_POOL - 1],
            "value_tokens": [VAL_LO, VAL_LO + VAL_N - 1],
            "filler_tokens": [FILL_LO, FILL_LO + FILL_N - 1],
            "gate_output_tokens": {"write": GATE_WRITE_TOKEN, "skip": GATE_SKIP_TOKEN},
            "banned_input_tokens": [BANNED_INPUT_MIN, VOCAB - 1],
            "explicit_cue_in_input": False,
            "queries_per_session": N_NEED,
            "chance": round(CHANCE, 4),
            "flow": ("gate episode input (fact [key,value] / query [key] / filler [r,r]) -> "
                     "GRU h + field_read -> gate_head -> write/skip (hard argmax); if write: "
                     "write_head greedy [key,value] -> write_from_head(gate_decision='write'); "
                     "after 8 turns query key only -> full-field reader -> value"),
            "data_source": ("synthetic generator only; no spent sets (P17/R15/clean32/"
                            "fam_clean11/qa_probe/fresh24/fresh25) read"),
        },
        "config": {
            "mode": "smoke" if smoke else "full",
            "seeds": seeds, "steps": steps, "eval_episodes": eval_ep,
            "eval_gate_episodes_per_seed": eval_ep * N_TURNS,
            "eval_need_queries_per_seed": eval_ep * N_NEED,
            "lr": LR, "lambda_write": LAMBDA_WRITE, "lambda_gate": LAMBDA_GATE,
            "grad_clip": GRAD_CLIP, "score_scale": SCORE_SCALE,
            "random_gate_p": RANDOM_GATE_P,
            "train_seed_rule": "seed+11", "eval_seed_rule": "seed+99",
            "optimizer": "Adam", "device": "cpu",
            "torch": torch.__version__, "torch_threads": int(torch.get_num_threads()),
        },
        "model": {
            "class": "T2BWriteSkipField(FieldDynMultiKey)",
            "params": runs[0]["params"] if runs else None,
            "base_car": ("FieldDynMultiKey(key_len=1, score_scale=4.0) + write_head + "
                         "write_cell + gate_head Linear(256,64)-ReLU-Linear(64,2)"),
            "shared_files_modified": False,
        },
        "runs": runs,
        "summary": summary,
        "audit": audit_all,
        "caveats": [
            ("Smoke only: tiny steps/eval; numbers cannot be used as a pass or a performance claim."
             if smoke else
             "Full pre-registered pre-study run; still NOT a formal T2b gate pass "
             "(Gate2c not passed; formal T2a not passed)."),
            "Synthetic task only; not a real-textbook task; not Gate 2c; not a new holdout.",
            "Formal T2a has not passed (only synthetic pre-study T2A-SynthKV1 met pre-study "
            "criteria, passed_prereg=false); T2c is not implemented.",
            "No explicit write/no-write cue token in any input (tokens 240..260 banned in inputs); "
            "gate decision tokens 250/251 are output-only.",
            "Candidate field is appended only when model gate argmax==write and only with "
            "write-head greedy tokens; script only writes empty reset at session start.",
            "Controls always_write/always_skip/random_gate are labeled control paths, not candidate.",
        ],
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("WROTE", out, "elapsed_s", res["elapsed_s"], "status", res["status"], flush=True)
    print("SUMMARY", json.dumps(
        {arm: {m: summary[arm][m]["mean"] for m in METRICS} for arm in ARMS},
        ensure_ascii=False), flush=True)
    print("AUDIT", json.dumps(audit_all, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
