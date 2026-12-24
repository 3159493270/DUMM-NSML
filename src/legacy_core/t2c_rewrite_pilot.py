# -*- coding: utf-8 -*-
"""t2c_rewrite_pilot.py — T2c synthetic pre-study pilot: error-feedback rewrite, NO correct label in input.

STATUS (Loop L9, W-T2c): pre-registration + minimal runnable smoke skeleton. SMOKE ONLY.
- NOT a formal T2c gate pass. Formal T2c per W4 roadmap needs Gate2c passed + formal T2a passed
  + formal T2b passed + same car/task/checkpoint + a separate formal pre-registration.
- Formal T2a/T2b have NOT passed either (only independent synthetic pre-studies
  T2A-SynthKV1 / T2B-SynthKV2b met their pre-study criteria; passed_prereg=false).
- Gate2c is NOT passed. T3 stays locked. T2c is NOT done.
- This file is the independent synthetic pre-study T2C-SynthKV3 (see t2c_pre_registration.md).
- Reuses shared NSML field/reader classes READ-ONLY (native_field_multikey.FieldDynMultiKey,
  native_unified_dyn, native_unified_small). It does NOT modify shared code/data/checkpoints.
- No spent sets (P17/R15/clean32/fam_clean11/qa_probe/fresh24/fresh25) and no new_holdout_v1
  are read or used. No network, no comments/publishing, no "AGI/large model" claims.
- Old v57 E2i (UnifiedTokenGPT toy, 6 classes) is a different car; its numbers are NOT used
  here as evidence or thresholds. Only the "on-policy collect actual model errors" idea is reused.

Task T2C-SynthKV3 (synthetic, reproducible):
  vocab: key tokens 0..127; value tokens 128..143; ERR feedback token 249 (rewrite input only).
  episode: 16 slots; keys = 16 distinct sampled from 0..127; values = permutation of all 16
  value tokens; facts random-ordered (key,value); queries = all 16 keys once (random order).
  fault injection: one fault slot f gets its WRITE-INPUT value replaced by donor slot d's value
  (write head transcribes faithfully); field therefore holds one duplicated value (donor's) and
  one missing value (fault slot's true value). "对部分槽给错 value" is input-level injection;
  candidate field writes go ONLY through write_from_head() (source='write_head').
  initial readback: query key only -> _op_multi(qin, mem_on=True, use_slots=True) -> value class.
  rewrite: input = [query_key, wrong_token, ERR] (training and test); wrong_token is the model's
  ACTUAL readback argmax on a wrong query (on-policy); true value is NEVER in the input.
  rewrite head: GRU(embed(ids)) last hidden + mean(embed(field value tokens)) -> Linear(2D,V);
  emits one corrected value token; rewrite_from_head() replaces ONLY the value of the slot whose
  key == query_key (preferring value == wrong_token); key column never touched; then re-read.
  two-stage training: stage1 clean warmup (write_ce + read_ce); stage2 freeze write_head/write_cell,
  fault episodes + on-policy rewrite_ce.
  controls (eval arms, same episode / same initial field / same reader): model_rewrite /
  no_rewrite / random_rewrite / script_rewrite (oracle upper bound only) /
  rewrite_without_feedback (W4 control) / diagnostic model_rewrite_feedback_only ([wrong, ERR]).

Audit hooks:
  * `T2CRewriteField.__setattr__` raises (and increments audit_counts['direct_script_writes'])
    on any direct `field_ids = ...` assignment outside the audited write methods.
  * candidate writes: write_from_head() + rewrite_from_head(); ledger records tokens / input_hash
    / model_hash; controls use labeled set_control_field(source=control:*).
  * eval replay recomputes write tokens + rewrite tokens from the same model and rebuilds the
    field; compares tokens and field; ledger rebuild compared to final field.
  * leak scans: query inputs must be key-only; candidate/diag rewrite inputs must never contain
    the true value token; >=240 tokens in rewrite inputs only ERR=249 (exactly one per rewrite).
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

# ---- task / model constants (frozen in t2c_pre_registration.md) ----
DIM = UD.D                 # 128
VOCAB = US.V               # 261
KEY_LO, KEY_POOL = 0, 128  # key tokens 0..127
VAL_LO, VAL_N = 128, 16    # value tokens 128..143
ERR_TOKEN = 249            # feedback token: rewrite input only; NOT a correct label
N_SLOTS = 16               # 16 slots per episode; values = permutation of all 16 value tokens
KEY_LEN = 1                # slot = [key, value] (2 tokens)
Q_PER_EP = 16              # query every key exactly once (random order)
SCORE_SCALE = 4.0
CHANCE = 1.0 / VAL_N       # 0.0625
LR = 3e-3
LAMBDA_WRITE = 1.0
LAMBDA_REWRITE = 1.0
GRAD_CLIP = 1.0

REQUIRED_CONTROLS = ["no_rewrite", "random_rewrite", "script_rewrite",
                     "rewrite_without_feedback"]
PRIMARY_ARMS = ["model_rewrite"] + REQUIRED_CONTROLS
DIAG_ARMS = ["model_rewrite_feedback_only"]
ALL_ARMS = PRIMARY_ARMS + DIAG_ARMS
CONTROL_SOURCES = ["no_rewrite", "random_rewrite", "script_rewrite",
                   "rewrite_without_feedback", "model_rewrite_feedback_only"]

# full pre-registered pre-study configuration (NOT run in Loop L9)
FULL_SEEDS = [20261231, 20261232, 20261233]
FULL_WARMUP_STEPS = 500
FULL_REWRITE_STEPS = 1500
FULL_EVAL_EP = 50
# smoke configuration (this round only)
SMOKE_SEEDS = [20261231]
SMOKE_WARMUP_STEPS = 200
SMOKE_REWRITE_STEPS = 80
SMOKE_EVAL_EP = 4

OUT_SMOKE = os.path.join(HERE, "t2c_smoke_results.json")
OUT_FULL = os.path.join(HERE, "t2c_full_results.json")  # future round only
PREREG = os.path.join(HERE, "t2c_pre_registration.md")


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


def replace_value_for_key(field_ids, key, new_value, key_len=KEY_LEN, prefer_value=None):
    """Pure helper: replace the value column of ONE slot whose key == `key`.

    Prefers a slot whose current value == prefer_value (the actual wrong token); else the
    first matching slot. Never touches the key column. Returns (new_flat, ok, reason).
    """
    fids = torch.as_tensor(field_ids, dtype=torch.long)
    stride = key_len + 1
    n = int(fids.numel()) // stride
    if n <= 0:
        return fids.clone(), False, "empty_field"
    slots = fids[:n * stride].view(n, stride).clone()
    matches = (slots[:, 0] == int(key)).nonzero(as_tuple=False).flatten().tolist()
    if not matches:
        return fids.clone(), False, "no_slot_for_key"
    target = None
    if prefer_value is not None:
        for i in matches:
            if int(slots[i, key_len].item()) == int(prefer_value):
                target = int(i)
                break
    if target is None:
        target = int(matches[0])
    slots[target, key_len] = int(new_value)
    tail = fids[n * stride:]
    return torch.cat([slots.reshape(-1), tail], 0), True, "ok"


class T2CRewriteField(FieldDynMultiKey):
    """Shared NSML field/reader car + write head + audit hooks + feedback rewrite head."""

    def __init__(self, key_len=KEY_LEN, score_scale=SCORE_SCALE):
        super().__init__(key_len=key_len, score_scale=score_scale)
        self.write_head = nn.Linear(DIM, VOCAB)
        self.write_cell = nn.GRUCell(DIM, DIM)
        self.rewrite_head = nn.Linear(2 * DIM, VOCAB)
        self._audit_counts = {
            "write_from_head_calls": 0,
            "rewrite_from_head_calls": 0,
            "rewrite_unapplicable": 0,
            "direct_script_writes": 0,
            "field_resets": 0,
        }
        for src in CONTROL_SOURCES:
            self._audit_counts["control_field_sets:" + src] = 0
        self._allow_field_write = False
        self.ledger = []
        self.rewrite_ledger = []
        self.control_ledger = []

    # ---- audit hook: field writes only via audited methods ----
    def __setattr__(self, name, value):
        if name == "field_ids" and "field_ids" in getattr(self, "_buffers", {}):
            if not getattr(self, "_allow_field_write", False):
                counts = self.__dict__.get("_audit_counts")
                if isinstance(counts, dict):
                    counts["direct_script_writes"] = int(
                        counts.get("direct_script_writes", 0)) + 1
                raise AssertionError(
                    "T2C audit: direct field_ids assignment outside audited write method")
        super().__setattr__(name, value)

    def _set_field_guarded(self, flat):
        self._allow_field_write = True
        try:
            self.field_ids = flat
        finally:
            self._allow_field_write = False

    # ---- audited field writers ----
    def reset_field(self, *, step=0, seed=0, reason="episode_start"):
        """Allowed script op: EMPTY-field initialization at episode start only."""
        self._audit_counts["field_resets"] = int(
            self._audit_counts.get("field_resets", 0)) + 1
        self._set_field_guarded(torch.zeros(0, dtype=torch.long))
        return 0

    def write_from_head(self, tokens, *, step, seed, input_hash, model_hash,
                        source="write_head"):
        """CANDIDATE initial write entrance: only write-head greedy tokens append."""
        if source != "write_head":
            raise AssertionError("T2C audit: candidate writes must have source='write_head'")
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
                "step": int(step), "seed": int(seed),
                "tokens": [int(x) for x in row],
                "input_hash": str(input_hash), "model_hash": str(model_hash),
            })
        self._audit_counts["write_from_head_calls"] += 1
        return int(flat.numel())

    def rewrite_from_head(self, token, *, query_key, wrong_token=None,
                          step=0, seed=0, input_hash="", model_hash="",
                          source="rewrite_head"):
        """CANDIDATE rewrite entrance: replaces ONLY the value of slot key==query_key."""
        if source != "rewrite_head":
            raise AssertionError("T2C audit: candidate rewrites must have source='rewrite_head'")
        token = int(token)
        if not (VAL_LO <= token < VAL_LO + VAL_N):
            raise AssertionError("rewrite token must be a value token in [128,143]")
        new_ids, ok, reason = replace_value_for_key(
            self.field_ids.detach(), query_key, token,
            key_len=self.key_len, prefer_value=wrong_token)
        self._set_field_guarded(new_ids)
        self.rewrite_ledger.append({
            "source": "rewrite_head", "candidate": True,
            "step": int(step), "seed": int(seed),
            "query_key": int(query_key),
            "wrong_token": None if wrong_token is None else int(wrong_token),
            "emitted_token": int(token), "applied": bool(ok), "reason": reason,
            "input_hash": str(input_hash), "model_hash": str(model_hash),
        })
        self._audit_counts["rewrite_from_head_calls"] += 1
        if not ok:
            self._audit_counts["rewrite_unapplicable"] += 1
        return bool(ok)

    def set_control_field(self, flat, *, source, step=0, seed=0):
        """Labeled CONTROL field snapshot setter. Never used by the candidate path."""
        if source not in CONTROL_SOURCES:
            raise AssertionError(f"unknown control source {source!r}")
        flat = torch.as_tensor(flat, dtype=torch.long).detach().reshape(-1).clone()
        self._set_field_guarded(flat)
        self.control_ledger.append({
            "source": "control:" + source, "control": True,
            "step": int(step), "seed": int(seed), "len": int(flat.numel()),
        })
        self._audit_counts["control_field_sets:" + source] = int(
            self._audit_counts.get("control_field_sets:" + source, 0)) + 1
        return int(flat.numel())

    # ---- write head forward (T2b-style, no explicit cue) ----
    def write_encode(self, ids):
        x = torch.as_tensor(ids, dtype=torch.long)
        if x.dim() == 1:
            x = x[None]
        h, _ = self.gru(self.embed(x))
        h = h[:, -1]
        return h, self.write_head(h)

    def write_loss_and_tokens(self, ids):
        """Fact-shaped [N,2] = [key,value]: write CE (teacher-forced) + greedy emitted tokens."""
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
        """Deterministic greedy write-head tokens (field write + replay audit)."""
        h, logits_k = self.write_encode(ids)
        pred_k = torch.argmax(logits_k, dim=-1).long()
        h2 = self.write_cell(self.embed(pred_k), h)
        pred_v = torch.argmax(self.write_head(h2), dim=-1).long()
        return torch.stack([pred_k, pred_v], dim=1)

    # ---- rewrite head forward ----
    def _field_value_summary(self, field_ids=None):
        fids = self.field_ids if field_ids is None else field_ids
        fids = torch.as_tensor(fids, dtype=torch.long)
        n = int(fids.numel()) // (self.key_len + 1)
        if n <= 0:
            return torch.zeros(DIM, dtype=self.embed.weight.dtype,
                               device=self.embed.weight.device)
        slots = fids[: n * (self.key_len + 1)].view(n, self.key_len + 1)
        vals = slots[:, self.key_len]
        return self.embed(vals).mean(dim=0)

    def rewrite_logits(self, ids, field_ids=None):
        """[h_in(GRU over ids last hidden) ; mean embed of field value column] -> logits [V]."""
        x = torch.as_tensor(ids, dtype=torch.long)
        if x.dim() == 2:
            x = x.reshape(-1)
        h_in = self.gru(self.embed(x)[None])[0][0, -1]
        f_sum = self._field_value_summary(field_ids)
        return self.rewrite_head(torch.cat([h_in, f_sum], dim=-1))

    @torch.no_grad()
    def rewrite_value_token(self, ids, field_ids=None):
        """Greedy corrected value token (128..143). Does NOT modify the field."""
        lg = self.rewrite_logits(ids, field_ids)
        cls = int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]).item())
        return VAL_LO + cls


def make_clean_episode(g):
    """Stage-1 clean episode: 16 (key,value) facts + 16 query keys (all keys once)."""
    keys = torch.randperm(KEY_POOL, generator=g)[:N_SLOTS] + KEY_LO
    vals = torch.randperm(VAL_N, generator=g) + VAL_LO
    order = torch.randperm(N_SLOTS, generator=g)
    fact_keys = keys[order]
    fact_vals = vals[order]
    q_order = torch.randperm(N_SLOTS, generator=g)
    q_keys = fact_keys[q_order]
    q_targets = (fact_vals[q_order] - VAL_LO).long()
    return {"fact_keys": fact_keys, "fact_vals": fact_vals,
            "facts": torch.stack([fact_keys, fact_vals], dim=1),
            "q_keys": q_keys, "q_targets": q_targets}


def make_fault_episode(g):
    """T2C-SynthKV3 episode: one fault slot's write-input value replaced by donor's value."""
    keys = torch.randperm(KEY_POOL, generator=g)[:N_SLOTS] + KEY_LO
    vals = torch.randperm(VAL_N, generator=g) + VAL_LO
    order = torch.randperm(N_SLOTS, generator=g)
    fact_keys = keys[order]
    fact_vals = vals[order]
    f = int(torch.randint(0, N_SLOTS, (1,), generator=g).item())
    d = int(torch.randint(0, N_SLOTS - 1, (1,), generator=g).item())
    if d >= f:
        d += 1
    corr_vals = fact_vals.clone()
    corr_vals[f] = fact_vals[d]   # fault slot write-input value = donor's value (duplicate)
    facts_corrupt = torch.stack([fact_keys, corr_vals], dim=1)
    q_order = torch.randperm(N_SLOTS, generator=g)
    q_keys = fact_keys[q_order]
    q_targets = (fact_vals[q_order] - VAL_LO).long()
    return {
        "fact_keys": fact_keys, "fact_vals": fact_vals,
        "corr_vals": corr_vals, "facts_corrupt": facts_corrupt,
        "fault_idx": f, "donor_idx": d,
        "fault_key": int(fact_keys[f].item()),
        "fault_true_val": int(fact_vals[f].item()),
        "fault_wrong_val": int(fact_vals[d].item()),
        "q_keys": q_keys, "q_targets": q_targets,
    }


def _mean_last(vals, k=20):
    return round(sum(vals[-k:]) / max(1, min(k, len(vals))), 4) if vals else 0.0


def _mean_first(vals, k=10):
    return round(sum(vals[:k]) / max(1, min(k, len(vals))), 4) if vals else 0.0


def train_seed(seed, warmup_steps, rewrite_steps, eval_ep, verbose=True):
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    m = T2CRewriteField()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed + 11)

    s1_read, s1_write = [], []
    s2_read, s2_write, s2_rewrite = [], [], []
    gn_hist = []
    nonfinite = 0
    s2_onpolicy = 0
    s2_skipped_correct = 0
    s2_rw_inputs_scanned = 0
    s2_rw_true_hits = 0
    s2_rw_err_tokens = 0
    s2_rw_banned = 0
    s2_rw_acc_hits = 0
    s2_fault_wrong = 0
    s2_steps = 0
    s2_rw_acc_hist = []
    s2_wkey, s2_wval = [], []

    # ================= stage 1: clean warmup =================
    s1_t0 = time.perf_counter()
    for step in range(1, warmup_steps + 1):
        ep = make_clean_episode(g)
        m.reset_field(step=step, seed=seed, reason="train_clean_start")
        mh = param_hash(m)
        facts = ep["facts"]
        tokens, write_ce, wstat = m.write_loss_and_tokens(facts)
        m.write_from_head(tokens, step=step, seed=seed,
                          input_hash=tensor_hash(facts), model_hash=mh,
                          source="write_head")
        read_losses = []
        for j in range(ep["q_keys"].numel()):
            qin = ep["q_keys"][j:j + 1]
            lg = m._op_multi(qin, mem_on=True, use_slots=True)[-1]
            read_losses.append(F.cross_entropy(
                lg[VAL_LO:VAL_LO + VAL_N][None], ep["q_targets"][j:j + 1]))
        read_ce = torch.stack(read_losses).mean()
        loss = read_ce + LAMBDA_WRITE * write_ce
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP))
        opt.step()
        rv, wv = float(read_ce.detach()), float(write_ce.detach())
        s1_read.append(rv)
        s1_write.append(wv)
        gn_hist.append(gn)
        if not (math.isfinite(rv) and math.isfinite(wv) and math.isfinite(gn)):
            nonfinite += 1
        if verbose and (step == 1 or step % max(1, warmup_steps // 5) == 0 or step == warmup_steps):
            print(f"[s1] seed {seed} step {step}/{warmup_steps} read_ce {rv:.3f} "
                  f"write_ce {wv:.3f} w_key {wstat['write_key_acc']:.3f} "
                  f"w_val {wstat['write_value_acc']:.3f} gnorm {gn:.3f}", flush=True)
    stage1_s = time.perf_counter() - s1_t0

    # ================= stage 2: feedback rewrite (write head frozen) =================
    for p in m.write_head.parameters():
        p.requires_grad = False
    for p in m.write_cell.parameters():
        p.requires_grad = False
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt2 = torch.optim.Adam(trainable, lr=LR)
    s2_t0 = time.perf_counter()
    for step in range(1, rewrite_steps + 1):
        ep = make_fault_episode(g)
        m.reset_field(step=step, seed=seed, reason="train_fault_start")
        mh = param_hash(m)
        facts = ep["facts_corrupt"]
        tokens, write_ce, wstat = m.write_loss_and_tokens(facts)
        m.write_from_head(tokens, step=step, seed=seed,
                          input_hash=tensor_hash(facts), model_hash=mh,
                          source="write_head")
        read_losses = []
        rewrite_ce = None
        rw_correct = None
        for j in range(ep["q_keys"].numel()):
            q_key = int(ep["q_keys"][j].item())
            q_tgt = ep["q_targets"][j]
            qin = ep["q_keys"][j:j + 1]
            lg = m._op_multi(qin, mem_on=True, use_slots=True)[-1]
            if q_key == ep["fault_key"]:
                s2_steps += 1
                pred_cls = int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]).detach().item())
                pred_tok = VAL_LO + pred_cls
                if pred_tok != ep["fault_true_val"]:
                    s2_fault_wrong += 1
                    rw_ids = torch.tensor([q_key, pred_tok, ERR_TOKEN], dtype=torch.long)
                    toks = rw_ids.tolist()
                    s2_rw_inputs_scanned += 1
                    if ep["fault_true_val"] in toks:
                        s2_rw_true_hits += 1
                    s2_rw_err_tokens += sum(1 for t in toks if t == ERR_TOKEN)
                    if any(t >= 240 and t != ERR_TOKEN for t in toks):
                        s2_rw_banned += 1
                    lg_r = m.rewrite_logits(rw_ids)
                    rewrite_ce = F.cross_entropy(
                        lg_r[VAL_LO:VAL_LO + VAL_N][None],
                        torch.tensor([ep["fault_true_val"] - VAL_LO]))
                    rw_cls = int(torch.argmax(lg_r[VAL_LO:VAL_LO + VAL_N]).detach().item())
                    rw_correct = int(VAL_LO + rw_cls == ep["fault_true_val"])
                    s2_rw_acc_hits += rw_correct
                    s2_onpolicy += 1
                else:
                    s2_skipped_correct += 1
            else:
                read_losses.append(F.cross_entropy(
                    lg[VAL_LO:VAL_LO + VAL_N][None], q_tgt[None]))
        read_ce = torch.stack(read_losses).mean()
        parts = [read_ce, LAMBDA_WRITE * write_ce]
        if rewrite_ce is not None:
            parts.append(LAMBDA_REWRITE * rewrite_ce)
        loss = sum(parts)
        opt2.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP))
        opt2.step()
        rv = float(read_ce.detach())
        wv = float(write_ce.detach())
        s2_read.append(rv)
        s2_write.append(wv)
        s2_wkey.append(wstat["write_key_acc"])
        s2_wval.append(wstat["write_value_acc"])
        if rewrite_ce is not None:
            s2_rewrite.append(float(rewrite_ce.detach()))
            s2_rw_acc_hist.append(float(rw_correct))
        gn_hist.append(gn)
        okfinite = math.isfinite(rv) and math.isfinite(wv) and math.isfinite(gn)
        if rewrite_ce is not None:
            okfinite = okfinite and math.isfinite(float(rewrite_ce.detach()))
        if not okfinite:
            nonfinite += 1
        if verbose and (step == 1 or step % max(1, rewrite_steps // 5) == 0
                        or step == rewrite_steps):
            rws = f"{float(rewrite_ce.detach()):.3f}" if rewrite_ce is not None else "NA"
            print(f"[s2] seed {seed} step {step}/{rewrite_steps} read_ce {rv:.3f} "
                  f"write_ce {wv:.3f} rewrite_ce {rws} onpolicy {s2_onpolicy} "
                  f"rw_acc {_mean_last(s2_rw_acc_hist, 20):.3f} gnorm {gn:.3f}", flush=True)
    stage2_s = time.perf_counter() - s2_t0

    train_s = time.perf_counter() - t0
    ev = evaluate(m, seed, eval_ep)
    ev.update({
        "seed": seed,
        "params": sum(p.numel() for p in m.parameters()),
        "warmup_steps": warmup_steps,
        "rewrite_steps": rewrite_steps,
        "eval_episodes": eval_ep,
        "train_s": round(train_s, 2),
        "stage1_s": round(stage1_s, 2),
        "stage2_s": round(stage2_s, 2),
        "loss": {
            "stage1_read_first10_mean": _mean_first(s1_read),
            "stage1_read_last20_mean": _mean_last(s1_read),
            "stage1_write_first10_mean": _mean_first(s1_write),
            "stage1_write_last20_mean": _mean_last(s1_write),
            "stage2_read_first10_mean": _mean_first(s2_read),
            "stage2_read_last20_mean": _mean_last(s2_read),
            "stage2_write_first10_mean": _mean_first(s2_write),
            "stage2_write_last20_mean": _mean_last(s2_write),
            "stage2_rewrite_first10_mean": _mean_first(s2_rewrite),
            "stage2_rewrite_last20_mean": _mean_last(s2_rewrite),
            "grad_norm_last20_mean": _mean_last(gn_hist),
            "grad_norm_max": round(max(gn_hist) if gn_hist else 0.0, 4),
            "nonfinite_steps": int(nonfinite),
        },
        "train_diag": {
            "on_policy_rewrite_samples": int(s2_onpolicy),
            "fault_readback_correct_skipped": int(s2_skipped_correct),
            "fault_readback_wrong_rate": round(s2_fault_wrong / max(1, s2_steps), 4),
            "rewrite_train_inputs_scanned": int(s2_rw_inputs_scanned),
            "rewrite_train_input_true_value_hits": int(s2_rw_true_hits),
            "rewrite_train_input_err_tokens": int(s2_rw_err_tokens),
            "rewrite_train_input_banned_tokens": int(s2_rw_banned),
            "rewrite_train_random_wrong_tokens": 0,
            "rewrite_train_acc_last20_mean": _mean_last(s2_rw_acc_hist, 20),
            "stage2_write_token_accuracy_key_mean": _mean_last(s2_wkey, max(1, len(s2_wkey))),
            "stage2_write_token_accuracy_value_mean": _mean_last(s2_wval, max(1, len(s2_wval))),
        },
    })
    return m, ev


def _match_tokens(a, b):
    """Return (hits, total) over flattened token tensors (length mismatch counts as misses)."""
    a = torch.as_tensor(a, dtype=torch.long).reshape(-1)
    b = torch.as_tensor(b, dtype=torch.long).reshape(-1)
    total = max(int(a.numel()), int(b.numel()))
    if total == 0:
        return 1, 1
    m = min(int(a.numel()), int(b.numel()))
    hits = int((a[:m] == b[:m]).sum().item())
    return hits, total


@torch.no_grad()
def evaluate(m, seed, eval_ep):
    """Frozen eval generator seed+99; same episodes for all arms. No tuning."""
    m.eval()
    g = torch.Generator().manual_seed(seed + 99)
    stats = {arm: {"fixed_n": 0, "ops": 0, "unapplicable": 0} for arm in ALL_ARMS}
    control_field_sets = {src: 0 for src in CONTROL_SOURCES}
    init_correct = 0
    init_total = 0
    init_wrong_total = 0
    fault_initial_wrong_eps = 0

    write_replay_hits = write_replay_total = 0
    rw_replay_hits = rw_replay_total = 0
    field_replay_hits = field_replay_total = 0
    ledger_match_hits = ledger_match_total = 0

    query_tokens_scanned = 0
    query_value_tokens = query_err_tokens = 0
    query_banned_tokens = query_nonkey_tokens = 0
    cand_rw_inputs = cand_rw_true_hits = cand_rw_err_tokens = cand_rw_banned = 0
    diag_inputs = diag_true_hits = diag_err_tokens = diag_banned = 0
    fault_was_wrong_eps = 0
    wkey_hits = wval_hits = wtotal = 0
    cand_rewrite_attempts = 0
    cand_rewrite_unapplicable = 0
    cand_ledger_entries_eval = 0
    rw_ledger_start_global = len(m.rewrite_ledger)
    eval_hash = hashlib.sha256()
    model_hash_eval = param_hash(m)

    for ep_i in range(eval_ep):
        ep = make_fault_episode(g)
        facts = ep["facts_corrupt"]
        q_keys = ep["q_keys"]
        q_targets = ep["q_targets"]
        eval_hash.update(facts.numpy().tobytes())
        eval_hash.update(q_keys.numpy().tobytes())
        eval_hash.update(q_targets.numpy().tobytes())

        # ---- input leak scan: query inputs must be key-only ----
        for qv in q_keys.tolist():
            query_tokens_scanned += 1
            if VAL_LO <= int(qv) < VAL_LO + VAL_N:
                query_value_tokens += 1
            if int(qv) == ERR_TOKEN:
                query_err_tokens += 1
            if int(qv) >= 240:
                query_banned_tokens += 1
            if int(qv) >= KEY_LO + KEY_POOL:
                query_nonkey_tokens += 1

        # ---- candidate write (write head greedy -> write_from_head only) ----
        m.reset_field(step=-(ep_i + 1), seed=seed, reason="eval_episode_start")
        write_tokens = m.write_tokens_greedy(facts)
        write_tokens_rep = m.write_tokens_greedy(facts)
        wh, wt = _match_tokens(write_tokens, write_tokens_rep)
        write_replay_hits += wh
        write_replay_total += wt
        m.write_from_head(write_tokens, step=-(ep_i + 1), seed=seed,
                          input_hash=tensor_hash(facts), model_hash=model_hash_eval,
                          source="write_head")
        wkey_hits += int((write_tokens[:, 0] == facts[:, 0]).sum().item())
        wval_hits += int((write_tokens[:, 1] == facts[:, 1]).sum().item())
        wtotal += int(write_tokens.shape[0])
        pre_rewrite_field = m.field_ids.detach().clone()

        # ---- initial readback (candidate field before any rewrite) ----
        wrong_queries = []
        ep_init_correct = 0
        ep_fault_wrong = False
        for j in range(q_keys.numel()):
            q_key = int(q_keys[j].item())
            true_tok = VAL_LO + int(q_targets[j].item())
            lg = m._op_multi(q_keys[j:j + 1], mem_on=True, use_slots=True)[-1]
            pred_tok = VAL_LO + int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]).item())
            if pred_tok == true_tok:
                ep_init_correct += 1
            else:
                wrong_queries.append((q_key, pred_tok, true_tok, j))
                if q_key == ep["fault_key"]:
                    ep_fault_wrong = True
        init_correct += ep_init_correct
        init_total += int(q_keys.numel())
        init_wrong_total += len(wrong_queries)
        fault_was_wrong_eps += int(ep_fault_wrong)

        # ---- candidate arm: model_rewrite (audited rewrite_from_head, sequential) ----
        rw_start = len(m.rewrite_ledger)
        stat_mr = stats["model_rewrite"]
        for (q_key, wrong_tok, true_tok, j) in wrong_queries:
            rw_ids = torch.tensor([q_key, wrong_tok, ERR_TOKEN], dtype=torch.long)
            toks = rw_ids.tolist()
            cand_rw_inputs += 1
            if true_tok in toks:
                cand_rw_true_hits += 1
            cand_rw_err_tokens += sum(1 for t in toks if t == ERR_TOKEN)
            if any(t >= 240 and t != ERR_TOKEN for t in toks):
                cand_rw_banned += 1
            emitted = m.rewrite_value_token(rw_ids)  # uses current candidate field
            ok = m.rewrite_from_head(
                emitted, query_key=q_key, wrong_token=wrong_tok,
                step=-(ep_i + 1), seed=seed, input_hash=tensor_hash(rw_ids),
                model_hash=model_hash_eval, source="rewrite_head")
            cand_rewrite_attempts += 1
            stat_mr["ops"] += 1
            if not ok:
                cand_rewrite_unapplicable += 1
                stat_mr["unapplicable"] += 1
        cand_entries = m.rewrite_ledger[rw_start:]
        cand_ledger_entries_eval += len(cand_entries)
        final_field = m.field_ids.detach().clone()

        # candidate re-read on its final (post-rewrite) field
        for (q_key, wrong_tok, true_tok, j) in wrong_queries:
            lg = m._op_multi(torch.tensor([q_key], dtype=torch.long),
                             mem_on=True, use_slots=True)[-1]
            pred_tok = VAL_LO + int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]).item())
            stat_mr["fixed_n"] += int(pred_tok == true_tok)

        # ---- independent replay + ledger/field consistency ----
        # (a) ledger rebuild from pre-rewrite field using ledger emitted tokens
        field_ledger = pre_rewrite_field.clone()
        for e in cand_entries:
            field_ledger, _ok_l, _r_l = replace_value_for_key(
                field_ledger, int(e["query_key"]), int(e["emitted_token"]),
                key_len=KEY_LEN, prefer_value=int(e["wrong_token"]))
        lh, lt = _match_tokens(field_ledger, final_field)
        ledger_match_hits += lh
        ledger_match_total += lt
        # (b) replay write tokens -> field; replay rewrite tokens sequentially
        field_rep = write_tokens_rep.reshape(-1).clone()
        if len(cand_entries) != len(wrong_queries):
            rw_replay_total += abs(len(cand_entries) - len(wrong_queries))
        for k, (q_key, wrong_tok, true_tok, j) in enumerate(wrong_queries):
            rw_ids = torch.tensor([q_key, wrong_tok, ERR_TOKEN], dtype=torch.long)
            emitted_rep = m.rewrite_value_token(rw_ids, field_ids=field_rep)
            rw_replay_total += 1
            actual_emitted = (int(cand_entries[k]["emitted_token"])
                              if k < len(cand_entries) else None)
            rw_replay_hits += int(emitted_rep == actual_emitted)
            field_rep, _ok_r, _r_r = replace_value_for_key(
                field_rep, q_key, emitted_rep, key_len=KEY_LEN, prefer_value=wrong_tok)
        fh, ft = _match_tokens(field_rep, final_field)
        field_replay_hits += fh
        field_replay_total += ft

        # ---- control arms (labeled control field sets; start from pre-rewrite field) ----
        for arm in PRIMARY_ARMS + DIAG_ARMS:
            if arm == "model_rewrite":
                continue
            arm_field = pre_rewrite_field.clone()
            sa = stats[arm]
            for idx, (q_key, wrong_tok, true_tok, j) in enumerate(wrong_queries):
                new_tok = None
                if arm == "no_rewrite":
                    break
                elif arm == "random_rewrite":
                    gg = torch.Generator().manual_seed(
                        int(seed) * 1000 + ep_i * 37 + idx * 3 + 13)
                    new_tok = VAL_LO + int(torch.randint(0, VAL_N, (1,), generator=gg).item())
                elif arm == "script_rewrite":
                    new_tok = true_tok  # oracle upper bound / leak sentinel only
                elif arm == "rewrite_without_feedback":
                    ids = torch.tensor([q_key], dtype=torch.long)
                    new_tok = m.rewrite_value_token(ids, field_ids=arm_field)
                elif arm == "model_rewrite_feedback_only":
                    ids = torch.tensor([wrong_tok, ERR_TOKEN], dtype=torch.long)
                    toks = ids.tolist()
                    diag_inputs += 1
                    if true_tok in toks:
                        diag_true_hits += 1
                    diag_err_tokens += sum(1 for t in toks if t == ERR_TOKEN)
                    if any(t >= 240 and t != ERR_TOKEN for t in toks):
                        diag_banned += 1
                    new_tok = m.rewrite_value_token(ids, field_ids=arm_field)
                else:
                    raise AssertionError(f"unknown arm {arm}")
                arm_field, ok_c, _rc = replace_value_for_key(
                    arm_field, q_key, new_tok, key_len=KEY_LEN, prefer_value=wrong_tok)
                sa["ops"] += 1
                if not ok_c:
                    sa["unapplicable"] += 1
            m.set_control_field(arm_field, source=arm, step=-(ep_i + 1), seed=seed)
            control_field_sets[arm] += 1
            for (q_key, wrong_tok, true_tok, j) in wrong_queries:
                lg = m._op_multi(torch.tensor([q_key], dtype=torch.long),
                                 mem_on=True, use_slots=True)[-1]
                pred_tok = VAL_LO + int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]).item())
                sa["fixed_n"] += int(pred_tok == true_tok)

    arms_out = {}
    for arm in ALL_ARMS:
        s = stats[arm]
        iw = init_wrong_total
        fixed = int(s["fixed_n"])
        arms_out[arm] = {
            "fixed_n": fixed,
            "post_wrong_rate": (round(1.0 - fixed / iw, 4) if iw > 0 else None),
            "fix_rate": (round(fixed / iw, 4) if iw > 0 else None),
            "post_readback_acc": round((init_correct + fixed) / max(1, init_total), 4),
            "ops": int(s["ops"]),
            "unapplicable": int(s["unapplicable"]),
        }

    labels_in_test = bool(
        query_value_tokens > 0 or query_err_tokens > 0 or query_banned_tokens > 0
        or query_nonkey_tokens > 0 or cand_rw_true_hits > 0 or cand_rw_banned > 0
        or diag_true_hits > 0 or diag_banned > 0)

    audit = {
        "direct_script_writes": int(m._audit_counts.get("direct_script_writes", 0)),
        "field_resets": int(m._audit_counts.get("field_resets", 0)),
        "candidate_write_calls_total": int(m._audit_counts.get("write_from_head_calls", 0)),
        "candidate_rewrite_calls_eval": int(cand_rewrite_attempts),
        "candidate_rewrite_ledger_entries_eval": int(cand_ledger_entries_eval),
        "candidate_rewrite_ledger_entries_total": int(len(m.rewrite_ledger)),
        "candidate_rewrite_unapplicable": int(cand_rewrite_unapplicable),
        "rewrite_calls_equal_initial_wrong": bool(
            cand_rewrite_attempts == init_wrong_total
            and (len(m.rewrite_ledger) - rw_ledger_start_global) == init_wrong_total),
        "query_tokens_scanned": int(query_tokens_scanned),
        "query_value_tokens": int(query_value_tokens),
        "query_err_tokens": int(query_err_tokens),
        "query_banned_tokens": int(query_banned_tokens),
        "query_nonkey_tokens": int(query_nonkey_tokens),
        "candidate_rewrite_inputs_scanned": int(cand_rw_inputs),
        "candidate_rewrite_input_true_value_hits": int(cand_rw_true_hits),
        "candidate_rewrite_input_err_tokens": int(cand_rw_err_tokens),
        "candidate_rewrite_input_banned_tokens": int(cand_rw_banned),
        "diag_feedback_only_inputs_scanned": int(diag_inputs),
        "diag_feedback_only_true_value_hits": int(diag_true_hits),
        "diag_feedback_only_err_tokens": int(diag_err_tokens),
        "diag_feedback_only_banned_tokens": int(diag_banned),
        "labels_in_test_input": labels_in_test,
        "eval_write_replay_match": round(write_replay_hits / max(1, write_replay_total), 6),
        "eval_rewrite_replay_match": round(rw_replay_hits / max(1, rw_replay_total), 6),
        "eval_field_replay_match": round(field_replay_hits / max(1, field_replay_total), 6),
        "eval_ledger_field_match": round(ledger_match_hits / max(1, ledger_match_total), 6),
        "control_field_sets": dict(control_field_sets),
        "write_token_accuracy_key": round(wkey_hits / max(1, wtotal), 4),
        "write_token_accuracy_value": round(wval_hits / max(1, wtotal), 4),
        "fault_query_initial_wrong_eps": int(fault_was_wrong_eps),
        "eval_inputs_sha256": eval_hash.hexdigest(),
        "model_hash_eval": model_hash_eval,
        "ledger_entries_total": int(len(m.ledger)),
        "control_ledger_entries_total": int(len(m.control_ledger)),
    }
    return {
        "initial_readback_acc": round(init_correct / max(1, init_total), 4),
        "initial_correct": int(init_correct),
        "initial_wrong_n": int(init_wrong_total),
        "eval_queries": int(init_total),
        "chance": round(CHANCE, 4),
        "arms": arms_out,
        "audit": audit,
    }


def _stats_over_seeds(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"mean": None, "std": None, "per_seed": []}
    mean = sum(vals) / len(vals)
    std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
    return {"mean": round(mean, 4), "std": round(std, 4),
            "per_seed": [round(v, 4) for v in vals]}


def summarize(runs):
    out = {}
    if not runs:
        return out
    out["initial_readback_acc"] = _stats_over_seeds(
        [r["initial_readback_acc"] for r in runs])
    out["initial_wrong_n"] = _stats_over_seeds([r["initial_wrong_n"] for r in runs])
    out["arms"] = {}
    for arm in ALL_ARMS:
        out["arms"][arm] = {}
        for metric in ("post_wrong_rate", "fix_rate", "post_readback_acc"):
            out["arms"][arm][metric] = _stats_over_seeds(
                [r["arms"][arm][metric] for r in runs])
    out["pooled"] = {}
    for arm in ALL_ARMS:
        iw = sum(int(r["initial_wrong_n"]) for r in runs)
        fixed = sum(int(r["arms"][arm]["fixed_n"]) for r in runs)
        out["pooled"][arm] = {
            "initial_wrong_n": int(iw), "fixed_n": int(fixed),
            "post_wrong_rate": (round(1.0 - fixed / iw, 4) if iw > 0 else None),
            "fix_rate": (round(fixed / iw, 4) if iw > 0 else None),
        }
    return out


def prestudy_verdict(runs, summary, audit_all):
    """§4 criteria of t2c_pre_registration.md; only for the full 3-seed pre-study.
    Still NOT a formal T2c gate pass."""
    if len(runs) != 3 or sorted(r["seed"] for r in runs) != sorted(FULL_SEEDS):
        return {"applicable": False, "met": False,
                "reason": ("needs exactly the 3 frozen seeds "
                           "[20261231, 20261232, 20261233]")}

    def arm_metric(run, arm, metric):
        return run["arms"][arm][metric]

    def all_ge(arm, metric, thr):
        return all((arm_metric(r, arm, metric) is not None
                    and arm_metric(r, arm, metric) >= thr) for r in runs)

    def all_le(arm, metric, thr):
        return all((arm_metric(r, arm, metric) is not None
                    and arm_metric(r, arm, metric) <= thr) for r in runs)

    def mean_arm(arm, metric):
        vals = [arm_metric(r, arm, metric) for r in runs]
        if any(v is None for v in vals):
            return None
        return sum(vals) / len(vals)

    pooled = summary["pooled"]
    p_model_post = pooled["model_rewrite"]["post_wrong_rate"]
    p_no_post = pooled["no_rewrite"]["post_wrong_rate"]
    p_model_fix = pooled["model_rewrite"]["fix_rate"]
    p_rand_fix = pooled["random_rewrite"]["fix_rate"]
    no_mean = mean_arm("no_rewrite", "post_wrong_rate")
    rand_mean = mean_arm("random_rewrite", "fix_rate")
    script_mean = mean_arm("script_rewrite", "fix_rate")

    checks = {
        "initial_readback_each_seed_ge_0.75": all(
            r["initial_readback_acc"] >= 0.75 for r in runs),
        "initial_readback_mean_ge_0.75": (
            summary["initial_readback_acc"]["mean"] is not None
            and summary["initial_readback_acc"]["mean"] >= 0.75),
        "initial_wrong_subset_each_seed_ge_20": all(
            r["initial_wrong_n"] >= 20 for r in runs),
        "model_rewrite_post_wrong_each_seed_le_0.30": all_le(
            "model_rewrite", "post_wrong_rate", 0.30),
        "model_rewrite_post_wrong_pooled_le_0.30": (
            p_model_post is not None and p_model_post <= 0.30),
        "no_rewrite_post_wrong_each_seed_ge_0.90": all_ge(
            "no_rewrite", "post_wrong_rate", 0.90),
        "no_rewrite_post_wrong_mean_ge_0.90": (
            no_mean is not None and no_mean >= 0.90),
        "random_rewrite_fix_each_seed_le_0.50": all_le(
            "random_rewrite", "fix_rate", 0.50),
        "random_rewrite_fix_mean_le_0.50": (
            rand_mean is not None and rand_mean <= 0.50),
        "script_rewrite_fix_mean_ge_0.90": (
            script_mean is not None and script_mean >= 0.90),
        "gap_no_rewrite_minus_model_post_wrong_ge_0.60": (
            p_no_post is not None and p_model_post is not None
            and (p_no_post - p_model_post) >= 0.60),
        "gap_model_minus_random_fix_ge_0.20": (
            p_model_fix is not None and p_rand_fix is not None
            and (p_model_fix - p_rand_fix) >= 0.20),
        "all_required_controls_present": (
            len(audit_all.get("control_missing", [])) == 0
            and all(audit_all["control_field_sets_sum"].get(k, 0) > 0
                    for k in REQUIRED_CONTROLS)),
        "direct_script_writes_zero": audit_all["direct_script_writes"] == 0,
        "labels_in_test_input_false": (not audit_all["labels_in_test_input"]),
        "query_inputs_clean": (
            audit_all["query_value_tokens_sum"] == 0
            and audit_all["query_err_tokens_sum"] == 0
            and audit_all["query_nonkey_tokens_sum"] == 0
            and audit_all["query_banned_tokens_sum"] == 0),
        "rewrite_input_true_value_hits_zero": (
            audit_all["candidate_rewrite_input_true_value_hits_sum"] == 0
            and audit_all["rewrite_train_input_true_value_hits_sum"] == 0
            and audit_all["diag_feedback_only_true_value_hits_sum"] == 0),
        "rewrite_input_err_tokens_exact": (
            audit_all["candidate_rewrite_input_err_tokens_sum"]
            == audit_all["candidate_rewrite_calls_eval_sum"]
            and audit_all["candidate_rewrite_input_banned_tokens_sum"] == 0
            and audit_all["rewrite_train_input_err_tokens_sum"]
            == audit_all["on_policy_rewrite_train_samples_sum"]
            and audit_all["rewrite_train_input_banned_tokens_sum"] == 0),
        "rewrite_calls_equal_initial_wrong": bool(
            audit_all["rewrite_calls_equal_initial_wrong"]),
        "rewrite_unapplicable_zero": audit_all["candidate_rewrite_unapplicable_sum"] == 0,
        "on_policy_rewrite_samples_positive": (
            audit_all["on_policy_rewrite_train_samples_sum"] > 0),
        "rewrite_train_random_wrong_tokens_zero": (
            audit_all["rewrite_train_random_wrong_tokens_sum"] == 0),
        "eval_write_replay_ge_0.999": (
            audit_all["eval_write_replay_match_min"] >= 0.999),
        "eval_rewrite_replay_ge_0.999": (
            audit_all["eval_rewrite_replay_match_min"] >= 0.999),
        "eval_field_replay_ge_0.999": (
            audit_all["eval_field_replay_match_min"] >= 0.999),
        "eval_ledger_field_match_ge_0.999": (
            audit_all["eval_ledger_field_match_min"] >= 0.999),
        "no_nonfinite": all(r["loss"]["nonfinite_steps"] == 0 for r in runs),
    }
    return {
        "applicable": True, "met": bool(all(checks.values())),
        "checks": checks,
        "feedback_necessity_diagnostic": {
            "model_rewrite_pooled_fix_rate": p_model_fix,
            "rewrite_without_feedback_pooled_fix_rate": pooled[
                "rewrite_without_feedback"]["fix_rate"],
            "model_rewrite_feedback_only_pooled_fix_rate": pooled[
                "model_rewrite_feedback_only"]["fix_rate"],
            "note": ("report-only; if rewrite_without_feedback ~= model_rewrite, do not claim "
                     "'feedback-driven'; only 'field-consistency rewrite' may be claimed"),
        },
        "note": ("T2C-SynthKV3 synthetic pre-study criteria only; NOT formal T2c gate pass; "
                 "formal T2a/T2b not passed; Gate2c not passed; T3 locked"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--rewrite-steps", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--prereg", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    if args.mode == "smoke":
        seeds = args.seeds or SMOKE_SEEDS
        warmup = args.warmup_steps or SMOKE_WARMUP_STEPS
        rew = args.rewrite_steps or SMOKE_REWRITE_STEPS
        eval_ep = args.eval_episodes or SMOKE_EVAL_EP
        out = args.out or OUT_SMOKE
        smoke = True
    else:
        seeds = args.seeds or FULL_SEEDS
        warmup = args.warmup_steps or FULL_WARMUP_STEPS
        rew = args.rewrite_steps or FULL_REWRITE_STEPS
        eval_ep = args.eval_episodes or FULL_EVAL_EP
        out = args.out or OUT_FULL
        smoke = False
    prereg_path = args.prereg or PREREG
    verbose = not args.quiet
    t_all = time.perf_counter()
    runs = []
    for seed in seeds:
        m, ev = train_seed(seed, warmup, rew, eval_ep, verbose=verbose)
        runs.append(ev)
        print("SEED", seed, "init_acc", ev["initial_readback_acc"],
              "arms", {arm: {k: ev["arms"][arm][k] for k in
                             ("post_wrong_rate", "fix_rate", "fixed_n")}
                       for arm in ALL_ARMS}, flush=True)
        print("SEED", seed, "audit_core", {
            k: ev["audit"][k] for k in (
                "direct_script_writes", "labels_in_test_input", "query_value_tokens",
                "candidate_rewrite_input_true_value_hits",
                "rewrite_calls_equal_initial_wrong", "eval_write_replay_match",
                "eval_rewrite_replay_match", "eval_field_replay_match",
                "eval_ledger_field_match", "candidate_rewrite_unapplicable")}, flush=True)
    summary = summarize(runs)

    def _s(key):
        return sum(r["audit"][key] for r in runs)

    control_field_sets_sum = {
        src: sum(r["audit"]["control_field_sets"].get(src, 0) for r in runs)
        for src in CONTROL_SOURCES
    }
    audit_all = {
        "direct_script_writes": max(r["audit"]["direct_script_writes"] for r in runs),
        "field_resets_min": min(r["audit"]["field_resets"] for r in runs),
        "candidate_write_calls_total_sum": _s("candidate_write_calls_total"),
        "candidate_rewrite_calls_eval_sum": _s("candidate_rewrite_calls_eval"),
        "candidate_rewrite_ledger_entries_eval_sum": _s(
            "candidate_rewrite_ledger_entries_eval"),
        "candidate_rewrite_unapplicable_sum": _s("candidate_rewrite_unapplicable"),
        "rewrite_calls_equal_initial_wrong": all(
            r["audit"]["rewrite_calls_equal_initial_wrong"] for r in runs),
        "query_tokens_scanned_sum": _s("query_tokens_scanned"),
        "query_value_tokens_sum": _s("query_value_tokens"),
        "query_err_tokens_sum": _s("query_err_tokens"),
        "query_banned_tokens_sum": _s("query_banned_tokens"),
        "query_nonkey_tokens_sum": _s("query_nonkey_tokens"),
        "candidate_rewrite_inputs_scanned_sum": _s("candidate_rewrite_inputs_scanned"),
        "candidate_rewrite_input_true_value_hits_sum": _s(
            "candidate_rewrite_input_true_value_hits"),
        "candidate_rewrite_input_err_tokens_sum": _s(
            "candidate_rewrite_input_err_tokens"),
        "candidate_rewrite_input_banned_tokens_sum": _s(
            "candidate_rewrite_input_banned_tokens"),
        "diag_feedback_only_inputs_scanned_sum": _s("diag_feedback_only_inputs_scanned"),
        "diag_feedback_only_true_value_hits_sum": _s(
            "diag_feedback_only_true_value_hits"),
        "diag_feedback_only_err_tokens_sum": _s("diag_feedback_only_err_tokens"),
        "diag_feedback_only_banned_tokens_sum": _s("diag_feedback_only_banned_tokens"),
        "labels_in_test_input": any(r["audit"]["labels_in_test_input"] for r in runs),
        "eval_write_replay_match_min": min(
            r["audit"]["eval_write_replay_match"] for r in runs),
        "eval_rewrite_replay_match_min": min(
            r["audit"]["eval_rewrite_replay_match"] for r in runs),
        "eval_field_replay_match_min": min(
            r["audit"]["eval_field_replay_match"] for r in runs),
        "eval_ledger_field_match_min": min(
            r["audit"]["eval_ledger_field_match"] for r in runs),
        "control_field_sets_sum": control_field_sets_sum,
        "control_missing": [src for src in REQUIRED_CONTROLS
                            if control_field_sets_sum.get(src, 0) == 0],
        "on_policy_rewrite_train_samples_sum": sum(
            r["train_diag"]["on_policy_rewrite_samples"] for r in runs),
        "fault_readback_correct_skipped_sum": sum(
            r["train_diag"]["fault_readback_correct_skipped"] for r in runs),
        "rewrite_train_inputs_scanned_sum": sum(
            r["train_diag"]["rewrite_train_inputs_scanned"] for r in runs),
        "rewrite_train_input_true_value_hits_sum": sum(
            r["train_diag"]["rewrite_train_input_true_value_hits"] for r in runs),
        "rewrite_train_input_err_tokens_sum": sum(
            r["train_diag"]["rewrite_train_input_err_tokens"] for r in runs),
        "rewrite_train_input_banned_tokens_sum": sum(
            r["train_diag"]["rewrite_train_input_banned_tokens"] for r in runs),
        "rewrite_train_random_wrong_tokens_sum": sum(
            r["train_diag"]["rewrite_train_random_wrong_tokens"] for r in runs),
        "write_token_accuracy_key_min": min(
            r["audit"]["write_token_accuracy_key"] for r in runs),
        "write_token_accuracy_value_min": min(
            r["audit"]["write_token_accuracy_value"] for r in runs),
        "ledger_entries_total": sum(r["audit"]["ledger_entries_total"] for r in runs),
        "candidate_rewrite_ledger_entries_total": sum(
            r["audit"]["candidate_rewrite_ledger_entries_total"] for r in runs),
        "control_ledger_entries_total": sum(
            r["audit"]["control_ledger_entries_total"] for r in runs),
    }

    res = {
        "status": "smoke_only" if smoke else "full_prereg_run",
        "smoke_only": bool(smoke),
        "gate": "T2c-pre-study-synth (T2C-SynthKV3); NOT formal T2c gate",
        "passed_prereg": False,
        "formal_t2c_pass_claimed": False,
        "formal_t2b_pass_claimed": False,
        "formal_t2a_pass_claimed": False,
        "formal_t2b_passed": False,
        "formal_t2a_passed": False,
        "gate2c_passed": False,
        "gate2c_status": ("not_passed; Gate 2/2b failed; Gate 2c read-copy track on "
                          "new_holdout_v1 evaluated once with passed_prereg=false "
                          "(A_ensemble .40 < .7667, below B_retrieval .5667; "
                          "gate2c_new_results.json); T2c pre-study accounted separately"),
        "t2a_status": ("only synthetic pre-study T2A-SynthKV1 prestudy_criteria_met=true; "
                       "passed_prereg=false; formal_t2a_pass_claimed=false "
                       "(t2a_full_results.json)"),
        "t2b_status": ("only synthetic pre-study T2B-SynthKV2b prestudy_criteria_met=true; "
                       "formal_t2b_pass_claimed=false; formal_t2a_passed=false; "
                       "gate2c_passed=false (t2b2_results.json)"),
        "t3_locked": True,
        "prestudy_criteria_met": (None if smoke else prestudy_verdict(
            runs, summary, audit_all)),
        "note": ("T2c synthetic pre-study T2C-SynthKV3 %s. %s"
                 "NOT a formal T2c gate pass; formal T2a/T2b not passed; Gate2c not passed; "
                 "T3 locked; no spent sets used; no new_holdout read; no comments/published; "
                 "old v57 numbers not used as evidence."
                 % ("smoke run" if smoke else "full 3-seed pre-study run",
                    "SMOKE ONLY: proves forward/backward, write-head -> fault field -> readback "
                    "-> on-policy wrong token -> rewrite_head -> rewrite_from_head -> re-read "
                    "plumbing and audit hooks. " if smoke else
                    "See prestudy_criteria_met (synthetic pre-study criteria only). ")),
        "prereg_file": os.path.basename(prereg_path),
        "prereg_sha256": file_sha256(prereg_path),
        "pilot_file": "t2c_rewrite_pilot.py",
        "pilot_sha256": file_sha256(os.path.abspath(__file__)),
        "task": {
            "name": "T2C-SynthKV3",
            "slots": N_SLOTS, "key_len": KEY_LEN, "queries_per_episode": Q_PER_EP,
            "key_tokens": [KEY_LO, KEY_LO + KEY_POOL - 1],
            "value_tokens": [VAL_LO, VAL_LO + VAL_N - 1],
            "err_token": ERR_TOKEN,
            "fault_injection": ("one fault slot per episode: its write-input value replaced by "
                                "donor slot's value; write head transcribes faithfully; field "
                                "has one duplicated value and one missing value (=fault slot's "
                                "true value); no script write of key/value slots"),
            "rewrite_train_input": ("[query_key, wrong_token, ERR]; wrong_token = actual model "
                                    "readback argmax (on-policy); true value never in input"),
            "rewrite_test_input": ("model_rewrite: [query_key, wrong_token, ERR]; diagnostic "
                                   "model_rewrite_feedback_only: [wrong_token, ERR]; no correct "
                                   "value token in any rewrite input"),
            "rewrite_without_feedback_input": "[query_key]",
            "chance": round(CHANCE, 4),
            "flow": ("clean warmup -> fault episode write ([key,corrupted value] -> write_head "
                     "greedy -> write_from_head) -> query every key once -> initial readback -> "
                     "initial-wrong subset -> [query_key, wrong_token, ERR] -> rewrite_head "
                     "(GRU hidden + field value-embedding mean) -> rewrite_from_head replaces "
                     "value only -> re-read"),
            "data_source": ("synthetic generator only; no spent sets (P17/R15/clean32/"
                            "fam_clean11/qa_probe/fresh24/fresh25) or new_holdout_v1 read"),
        },
        "config": {
            "mode": "smoke" if smoke else "full",
            "seeds": seeds,
            "warmup_steps": warmup,
            "rewrite_steps": rew,
            "total_steps_per_seed": warmup + rew,
            "eval_episodes": eval_ep,
            "eval_queries_per_seed": eval_ep * Q_PER_EP,
            "lr": LR, "lambda_write": LAMBDA_WRITE, "lambda_rewrite": LAMBDA_REWRITE,
            "grad_clip": GRAD_CLIP, "score_scale": SCORE_SCALE,
            "train_seed_rule": "seed+11", "eval_seed_rule": "seed+99",
            "optimizer": "Adam", "device": "cpu",
            "torch": torch.__version__, "torch_threads": int(torch.get_num_threads()),
        },
        "model": {
            "class": "T2CRewriteField(FieldDynMultiKey)",
            "params": runs[0]["params"] if runs else None,
            "base_car": ("FieldDynMultiKey(key_len=1, score_scale=4.0) + write_head + "
                         "write_cell + rewrite_head Linear(256,261)"),
            "shared_files_modified": False,
        },
        "runs": runs,
        "summary": summary,
        "audit": audit_all,
        "caveats": [
            ("Smoke only: tiny steps/eval; numbers cannot be used as a pass or a performance "
             "claim." if smoke else
             "Full pre-registered pre-study run; still NOT a formal T2c gate pass "
             "(Gate2c not passed; formal T2a/T2b not passed)."),
            "Synthetic task only; not a real-textbook task; not Gate 2c; not a new holdout.",
            ("Formal T2a/T2b not passed (only synthetic pre-studies T2A-SynthKV1 / "
             "T2B-SynthKV2b met their pre-study criteria, passed_prereg=false); Gate2c not "
             "passed; T3 locked."),
            ("Old v57 E2i is a different car (UnifiedTokenGPT toy, 6 classes); its numbers are "
             "NOT used as evidence or thresholds here."),
            ("Rewrite test input [query_key, wrong_token, ERR] contains no correct value token; "
             "feedback-only diag [wrong_token, ERR] reported separately; the correct value is "
             "recoverable only from internal field consistency (permutation missing value)."),
            ("Candidate field writes only via write_head (initial) and rewrite_head (rewrite); "
             "controls labeled control:*; script only builds data/loss/eval."),
        ],
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("WROTE", out, "elapsed_s", res["elapsed_s"], "status", res["status"], flush=True)
    print("SUMMARY", json.dumps({
        "initial_readback_acc": summary.get("initial_readback_acc"),
        "arms": {arm: {m: summary["arms"][arm][m]["mean"]
                       for m in ("post_wrong_rate", "fix_rate")} for arm in ALL_ARMS},
        "pooled": summary["pooled"],
    }, ensure_ascii=False), flush=True)
    print("AUDIT", json.dumps(audit_all, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
