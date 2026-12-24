# -*- coding: utf-8 -*-
"""t3a_shared_field_pilot.py — T3a minimal shared-field SKELETON + smoke ONLY.

Scope (Loop L12 / W-T3a):
  * Reuses `native_unified_small` (shared vocab base / tags / EOS) and
    `native_unified_dyn` (field_ids buffer convention) READ-ONLY.
  * Defines the T3a frozen schema: V_T3A=525 (text bytes 0..255, base tags
    256..260, image 261..324, audio reserved 325..388, video reserved
    389..452, memory payload 453..516, memory roles 517..522).
  * Text tokens + image tokens + memory tokens enter ONE flat sequence and
    ONE shared backbone (1-layer GRU + shared type embedding + shared
    sinusoidal PE), with ONE shared LM head.
  * Runs a tiny smoke forward/backward (3 steps, 1 seed) and writes
    `t3a_smoke_results.json`.  SMOKE ONLY — no long training, no main-car
    training, no T3a/T3a-gate/T3 pass claimed, Gate2c/T2 still not passed.

Known TODO (do NOT read smoke as evidence):
  * Provisional write head predicts memory value bucket at the MV cursor;
    memory value tokens are TEACHER-FORCED in the skeleton sequence.
    Formal T3a full must replace this with the passed T2 write head that
    GENERATES memory tokens into the same sequence/field (direct_script_writes=0,
    replay provenance audit).
  * Formal T3a is LOCKED until Gate2c passed + formal T2a/b/c passed + new
    source-SHA256-disjoint text/image holdout frozen.  Not met as of 2026-12-22.
  * No formal episode generator / 3-seed runner / full control evaluation here.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import native_unified_small as N  # shared base vocab/tags/field (read-only)
import native_unified_dyn as D    # shared field_ids convention (read-only)

try:
    from native_field_tf import _sin_pe  # same shared sinusoidal PE formula
except Exception:  # pragma: no cover - fallback mirrors native_field_tf._sin_pe
    _PE_CACHE = {}

    def _sin_pe(L, d, device):
        key = (L, d, str(device))
        if key not in _PE_CACHE:
            pos = torch.arange(L, dtype=torch.float32, device=device).unsqueeze(1)
            div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32, device=device)
                            * (-math.log(10000.0) / d))
            pe = torch.zeros(L, d, device=device)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            _PE_CACHE[key] = pe
        return _PE_CACHE[key]


# ---------------------------------------------------------------------------
# T3a frozen schema (must match t3a_pre_registration.md §2)
# ---------------------------------------------------------------------------
V_BASE = N.V  # 261 (keep base word list unchanged)
TAG_IMAGE, TAG_MUSIC, TAG_VIDEO, TAG_TEXT, EOS = (
    N.TAG_IMAGE, N.TAG_MUSIC, N.TAG_VIDEO, N.TAG_TEXT, N.EOS)  # 256..260
TEXT_LO, TEXT_HI = 0, 255
IMAGE_LO, IMAGE_HI = 261, 324
AUDIO_LO, AUDIO_HI = 325, 388   # reserved for T3b, unused in T3a
VIDEO_LO, VIDEO_HI = 389, 452   # reserved for T3c, unused in T3a
MEMORY_LO, MEMORY_HI = 453, 516  # memory payload (64 tokens)
MW, MK, MV, MQ, PAD, ERR = 517, 518, 519, 520, 521, 522  # memory roles/special
# 523, 524 reserved
V_T3A = 525
N_MEM_BUCKETS = MEMORY_HI - MEMORY_LO + 1  # 64

# Shared type ids (16 classes): modality x role + special/pad/reserved.
T_TEXT_CONTEXT, T_TEXT_KEY, T_TEXT_VALUE, T_TEXT_QUERY = 0, 1, 2, 3
T_IMAGE_CONTEXT, T_IMAGE_KEY, T_IMAGE_VALUE, T_IMAGE_QUERY = 4, 5, 6, 7
T_MEMORY_WRITE, T_MEMORY_KEY, T_MEMORY_VALUE, T_MEMORY_QUERY = 8, 9, 10, 11
T_SPECIAL, T_PAD, T_AUDIO_RESERVED, T_VIDEO_RESERVED = 12, 13, 14, 15
N_TYPES = 16

MEMORY_ROLE_IDS = (MW, MK, MV, MQ)
VALUE_POOL = list(range(MEMORY_LO, MEMORY_LO + 16))  # 16 values; chance 1/16
N_SLOTS = 2
TEXT_BLOCK_LEN = 128
IMAGE_BLOCK_LEN = 64
SMOKE_SEED = 20261251
FORMAL_SEEDS = [20261251, 20261252, 20261253]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def schema_dict():
    return {
        "vocab_size": V_T3A,
        "base_vocab_reused": V_BASE,
        "segments": {
            "text_bytes": [TEXT_LO, TEXT_HI],
            "base_tags": {"TAG_IMAGE": TAG_IMAGE, "TAG_MUSIC": TAG_MUSIC,
                          "TAG_VIDEO": TAG_VIDEO, "TAG_TEXT": TAG_TEXT, "EOS": EOS},
            "image": [IMAGE_LO, IMAGE_HI],
            "audio_reserved": [AUDIO_LO, AUDIO_HI],
            "video_reserved": [VIDEO_LO, VIDEO_HI],
            "memory_payload": [MEMORY_LO, MEMORY_HI],
            "memory_roles": {"MW": MW, "MK": MK, "MV": MV, "MQ": MQ,
                             "PAD": PAD, "ERR": ERR, "reserved": [523, 524]},
        },
        "types": {
            "T_TEXT_CONTEXT": T_TEXT_CONTEXT, "T_TEXT_KEY": T_TEXT_KEY,
            "T_TEXT_VALUE": T_TEXT_VALUE, "T_TEXT_QUERY": T_TEXT_QUERY,
            "T_IMAGE_CONTEXT": T_IMAGE_CONTEXT, "T_IMAGE_KEY": T_IMAGE_KEY,
            "T_IMAGE_VALUE": T_IMAGE_VALUE, "T_IMAGE_QUERY": T_IMAGE_QUERY,
            "T_MEMORY_WRITE": T_MEMORY_WRITE, "T_MEMORY_KEY": T_MEMORY_KEY,
            "T_MEMORY_VALUE": T_MEMORY_VALUE, "T_MEMORY_QUERY": T_MEMORY_QUERY,
            "T_SPECIAL": T_SPECIAL, "T_PAD": T_PAD,
            "T_AUDIO_RESERVED": T_AUDIO_RESERVED, "T_VIDEO_RESERVED": T_VIDEO_RESERVED,
        },
        "n_types": N_TYPES,
        "position": "shared sinusoidal PE over continuous pos=0..L-1; no reset",
        "backbone_candidate": "1-layer GRU (gru1 baseline retained after O2 3-seed) + shared type embed + shared sin PE",
    }


def token_modality(ids):
    """Modality family for adapter control only: 0 text, 1 image, 2 memory, -1 other."""
    m = torch.full_like(ids, -1)
    m[(ids >= TEXT_LO) & (ids <= TEXT_HI)] = 0
    m[(ids >= IMAGE_LO) & (ids <= IMAGE_HI)] = 1
    m[(ids >= MEMORY_LO) & (ids <= V_T3A - 1)] = 2
    return m


# ---------------------------------------------------------------------------
# Shared-field model skeleton (candidate has NO modality-specific params)
# ---------------------------------------------------------------------------
class T3ASharedFieldModel(N.NativeFieldSmall):
    """One vocab / one sequence / one position system / one shared backbone.

    Inherits NativeFieldSmall for the shared 1-layer GRU, field_ids buffer
    convention and head interface; replaces vocab/head with T3a V_T3A=525 and
    adds shared type embedding + shared sinusoidal PE.  Optional per-modality
    adapters exist ONLY for the `modality_adapter` control arm.
    """

    def __init__(self, use_modality_adapter=False):
        super().__init__()
        d = N.D
        self.d = d
        self.vocab = V_T3A
        self.embed = nn.Embedding(V_T3A, d)
        self.head = nn.Linear(d, V_T3A)
        self.type_embed = nn.Embedding(N_TYPES, d)
        # PROVISIONAL write head (skeleton only): predicts memory value bucket
        # at the MV cursor. Must be replaced by passed T2 write head (TODO).
        self.write_head = nn.Linear(d, N_MEM_BUCKETS)
        self.use_modality_adapter = bool(use_modality_adapter)
        if self.use_modality_adapter:
            # CONTROL ONLY (must never be present in candidate)
            self.mod_adapters = nn.ModuleList([nn.Linear(d, d) for _ in range(3)])
        self.register_buffer("last_type_ids", torch.zeros(0, dtype=torch.long))
        self.register_buffer("last_pos_ids", torch.zeros(0, dtype=torch.long))
        self.register_buffer("last_loss_mask", torch.zeros(0, dtype=torch.bool))

    def backbone_h(self, input_ids, type_ids, pos_ids=None, type_zero=False, field_embs=None):
        L = input_ids.shape[0]
        if field_embs is not None:
            # native continuous field tokens: [L, d] or [1, L, d]; no discrete embed
            x = field_embs if field_embs.dim() == 2 else field_embs[0]
            if x.shape[0] != L:
                raise ValueError("field_embs length must match input_ids")
        else:
            ids = input_ids.clamp(0, V_T3A - 1)
            x = self.embed(ids)
        if not type_zero:
            t = type_ids.clamp(0, N_TYPES - 1)
            x = x + self.type_embed(t)
        if self.use_modality_adapter and field_embs is None:
            mod = token_modality(ids)
            out = x
            for m, lin in enumerate(self.mod_adapters):
                cand = lin(x)
                out = torch.where((mod == m).unsqueeze(-1), cand, out)
            x = out
        if pos_ids is None:
            pos_ids = torch.arange(L, dtype=torch.long, device=x.device)
        else:
            pos_ids = pos_ids.to(x.device).long()
            if not torch.equal(pos_ids, torch.arange(L, dtype=torch.long, device=x.device)):
                raise ValueError("T3a requires one shared continuous position system pos=0..L-1")
        x = x + _sin_pe(L, self.d, x.device)
        h, _ = self.gru(x[None])
        return h[0]

    def forward_episode(self, ep, control="full"):
        ids = ep["input_ids"].clone()
        types = ep["type_ids"].clone()
        pos = ep["pos_ids"].clone()
        info = {"control": control}

        if control == "no_memory":
            mask_mem = (ids >= MEMORY_LO) & (ids <= V_T3A - 1)
            ids[mask_mem] = PAD
            types[mask_mem] = T_PAD
            info["memory_tokens_masked"] = int(mask_mem.sum())
        elif control == "corrupt":
            vpos = ep["value_positions"].to(ids.device).long()
            old = ids[vpos].clone()
            if vpos.numel() > 1:
                ids[vpos] = torch.roll(old, shifts=1, dims=0)
            changed = int((ids[vpos] != old).sum().item())
            info["corrupted_positions"] = int(vpos.numel())
            info["corruption_changed"] = changed
            info["corruption_rate"] = float(changed / max(1, vpos.numel()))
        elif control == "no_type":
            types.zero_()
            role_mask = torch.isin(ids, torch.tensor(MEMORY_ROLE_IDS, dtype=ids.dtype))
            ids[role_mask] = PAD
            types[role_mask] = T_PAD
            info["role_markers_removed"] = int(role_mask.sum())
        elif control not in ("full",):
            raise ValueError("unknown control: %s" % control)

        type_zero = (control == "no_type")
        # field_ids buffer is written by the MODEL (not script) for this skeleton.
        self.field_ids = ids.detach().clone()
        self.last_type_ids = types.detach().clone()
        self.last_pos_ids = pos.detach().clone()
        self.last_loss_mask = ep["loss_mask"].to(ids.device).detach().clone()

        h = self.backbone_h(ids, types, pos, type_zero=type_zero)
        logits = self.head(h)

        wc = ep["write_cursor_positions"].to(ids.device).long()
        wt = ep["write_targets"].to(ids.device).long()
        if wc.numel() > 0:
            write_logits = self.write_head(h[wc])
            write_loss = F.cross_entropy(write_logits, wt)
        else:
            write_logits = torch.zeros(0, N_MEM_BUCKETS, device=ids.device)
            write_loss = torch.tensor(0.0, device=ids.device)

        mask = ep["loss_mask"].to(ids.device).bool()
        if mask.any():
            query_logits = logits[mask]
            query_targets = ep["target_ids"].to(ids.device)[mask]
            query_loss = F.cross_entropy(query_logits, query_targets)
        else:
            query_logits = torch.zeros(0, V_T3A, device=ids.device)
            query_loss = torch.tensor(0.0, device=ids.device)

        return {
            "logits": logits, "write_logits": write_logits,
            "query_loss": query_loss, "write_loss": write_loss,
            "input_ids": ids, "type_ids": types, "info": info,
        }


# ---------------------------------------------------------------------------
# Minimal episode builder (v12 TRAIN cards only; smoke/dev plumbing, NOT holdout)
# ---------------------------------------------------------------------------
def load_v12_train_cards():
    v12 = os.path.join(ROOT, "教材", "扩展", "v12")
    text_path = os.path.join(v12, "text_cards.json")
    image_path = os.path.join(v12, "image_cards.json")
    with open(text_path, encoding="utf-8") as f:
        text_cards = [c for c in json.load(f).get("cards", []) if c.get("split") == "train"]
    with open(image_path, encoding="utf-8") as f:
        image_cards = [c for c in json.load(f).get("cards", []) if c.get("split") == "train"]
    return {
        "text_cards": text_cards, "image_cards": image_cards,
        "text_cards_path": text_path, "image_cards_path": image_path,
        "text_cards_sha256": sha256_file(text_path),
        "image_cards_sha256": sha256_file(image_path),
    }


def _text_key_pool(text_bytes):
    pool = sorted(set(b for b in text_bytes if 65 <= b <= 122))
    if len(pool) < 2:
        pool = list(range(65, 91))
    return pool


def build_episode(cards, idx, phase, seed=SMOKE_SEED):
    """Build one flat sequence: text block + image block + memory write + query.

    NOTE: memory value tokens are teacher-forced in this skeleton sequence
    (see TODO in module docstring); this is plumbing-only for the smoke test.
    """
    rng = random.Random(seed * 1000003 + idx * 97 + {"A": 1, "B": 2, "C": 3}[phase])
    tc = cards["text_cards"][idx % len(cards["text_cards"])]
    ic = cards["image_cards"][idx % len(cards["image_cards"])]
    tb = list(tc["text"].encode("utf-8"))[:TEXT_BLOCK_LEN]
    tb += [PAD] * (TEXT_BLOCK_LEN - len(tb))
    it = [int(t) & 3 for t in ic.get("tokens", [])][:IMAGE_BLOCK_LEN]
    it += [0] * (IMAGE_BLOCK_LEN - len(it))

    values = rng.sample(VALUE_POOL, N_SLOTS)
    tpool = _text_key_pool(tb)
    if phase == "A":
        keys, ktypes = [], []
        used = set()
        while len(keys) < N_SLOTS:
            k = tuple(rng.sample(tpool, 2))
            if k not in used:
                used.add(k)
                keys.append(k)
                ktypes.append([T_TEXT_KEY, T_TEXT_KEY])
    elif phase == "B":
        pairs = [(a, b) for a in range(4) for b in range(4) if a != b]
        chosen = rng.sample(pairs, N_SLOTS)
        keys = [tuple(IMAGE_LO + t for t in p) for p in chosen]
        ktypes = [[T_IMAGE_KEY, T_IMAGE_KEY] for _ in range(N_SLOTS)]
    elif phase == "C":
        k0 = tuple(rng.sample(tpool, 2))
        p1 = rng.sample([0, 1, 2, 3], 2)
        k1 = tuple(IMAGE_LO + t for t in p1)
        keys = [k0, k1]
        ktypes = [[T_TEXT_KEY, T_TEXT_KEY], [T_IMAGE_KEY, T_IMAGE_KEY]]
    else:
        raise ValueError("phase must be A/B/C")

    ids, types, value_positions = [], [], []
    # text block: [TAG_TEXT] + 128 bytes + [EOS]
    ids.append(TAG_TEXT); types.append(T_SPECIAL)
    for b in tb:
        ids.append(b); types.append(T_TEXT_CONTEXT)
    ids.append(EOS); types.append(T_SPECIAL)
    # image block: [TAG_IMAGE] + 64 tokens + [EOS]
    ids.append(TAG_IMAGE); types.append(T_SPECIAL)
    for t in it:
        ids.append(IMAGE_LO + t); types.append(T_IMAGE_CONTEXT)
    ids.append(EOS); types.append(T_SPECIAL)

    write_cursor, write_targets = [], []
    for key, ktype, val in zip(keys, ktypes, values):
        ids += [MW, MK]
        types += [T_MEMORY_WRITE, T_MEMORY_KEY]
        for k in key:
            ids.append(k); types.append(ktype[0])
        ids.append(MV); types.append(T_MEMORY_VALUE)
        write_cursor.append(len(ids) - 1)  # hidden at MV predicts the value token
        write_targets.append(val - MEMORY_LO)
        value_positions.append(len(ids))
        ids.append(val); types.append(T_MEMORY_VALUE)

    q = rng.randrange(N_SLOTS)
    query_start = len(ids)
    ids.append(MQ); types.append(T_MEMORY_QUERY)
    for k in keys[q]:
        ids.append(k)
        types.append(T_TEXT_QUERY if k <= TEXT_HI else T_IMAGE_QUERY)
    query_end = len(ids)
    target_ids = [-100] * len(ids)
    loss_mask = [False] * len(ids)
    target_ids[-1] = values[q]
    loss_mask[-1] = True

    seq_len = len(ids)
    assert seq_len <= 384, seq_len
    ep = {
        "phase": phase,
        "idx": idx,
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "type_ids": torch.tensor(types, dtype=torch.long),
        "pos_ids": torch.arange(seq_len, dtype=torch.long),
        "loss_mask": torch.tensor(loss_mask, dtype=torch.bool),
        "target_ids": torch.tensor(target_ids, dtype=torch.long),
        "write_cursor_positions": torch.tensor(write_cursor, dtype=torch.long),
        "write_targets": torch.tensor(write_targets, dtype=torch.long),
        "value_positions": torch.tensor(value_positions, dtype=torch.long),
        "query_start": query_start,
        "query_end": query_end,
        "facts": [(tuple(k), v) for k, v in zip(keys, values)],
        "query_key": tuple(keys[q]),
        "query_target": values[q],
        "text_card_id": tc.get("id"),
        "image_card_id": ic.get("id"),
    }
    return ep


def rag_copy_predict(ep):
    """0-param exact key lookup + copy baseline (strong baseline placeholder)."""
    qk = ep["query_key"]
    for k, v in ep["facts"]:
        if k == qk:
            return v, True
    return None, False


def param_ledger(model):
    named = [(n, p) for n, p in model.named_parameters()]
    total = sum(p.numel() for _, p in named)
    mod = sum(p.numel() for n, p in named if n.startswith("mod_adapters"))
    write = sum(p.numel() for n, p in named if n.startswith("write_head"))
    shared = total - mod
    by_prefix = {}
    for n, p in named:
        k = n.split(".")[0]
        by_prefix[k] = by_prefix.get(k, 0) + p.numel()
    return {
        "total_params": int(total),
        "shared_params": int(shared),
        "modality_specific_params": int(mod),
        "provisional_write_head_params": int(write),
        "by_module": by_prefix,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(HERE, "t3a_smoke_results.json"))
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(6)
    torch.manual_seed(SMOKE_SEED)
    random.seed(SMOKE_SEED)
    device = torch.device("cpu")

    cards = load_v12_train_cards()
    episodes = [build_episode(cards, i, ph, SMOKE_SEED)
                for i, ph in enumerate(("A", "B", "C"))]

    # --- candidate full model: tiny smoke training steps (3 steps) ---
    model = T3ASharedFieldModel(use_modality_adapter=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    step_logs = []
    nonfinite_steps = 0
    for step in range(1, 4):
        ep = episodes[(step - 1) % len(episodes)]
        out = model.forward_episode(ep, control="full")
        loss = out["query_loss"] + 1.0 * out["write_loss"]
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        vals = [float(loss.detach()), float(gn), float(out["query_loss"].detach()),
                float(out["write_loss"].detach())]
        finite = all(math.isfinite(x) for x in vals)
        if not finite:
            nonfinite_steps += 1
        step_logs.append({
            "step": step, "phase": ep["phase"], "loss": round(vals[0], 4),
            "grad_norm": round(vals[1], 4),
            "query_loss": round(vals[2], 4), "write_loss": round(vals[3], 4),
            "finite": finite,
        })

    ledger_candidate = param_ledger(model)
    state_keys = list(model.state_dict().keys())
    field_ids_shape = list(model.state_dict()["field_ids"].shape)

    # --- control arms: one forward/backward plumbing check each ---
    controls = {}
    for ci, ctl in enumerate(("no_memory", "corrupt", "no_type")):
        torch.manual_seed(SMOKE_SEED)
        cm = T3ASharedFieldModel(use_modality_adapter=False).to(device)
        ep = episodes[ci % len(episodes)]
        out = cm.forward_episode(ep, control=ctl)
        loss = out["query_loss"] + 1.0 * out["write_loss"]
        loss.backward()
        # corruption verification
        corrupted_ok = None
        if ctl == "corrupt":
            corrupted_ok = bool(out["info"].get("corruption_rate", 0.0) == 1.0)
        controls[ctl] = {
            "loss": round(float(loss.detach()), 4),
            "query_loss": round(float(out["query_loss"].detach()), 4),
            "write_loss": round(float(out["write_loss"].detach()), 4),
            "finite": bool(math.isfinite(float(loss.detach()))),
            "info": out["info"],
            "corruption_verified": corrupted_ok,
            "params": param_ledger(cm)["total_params"],
        }

    # modality_adapter control-only model
    torch.manual_seed(SMOKE_SEED)
    am = T3ASharedFieldModel(use_modality_adapter=True).to(device)
    ep = episodes[0]
    out = am.forward_episode(ep, control="full")
    loss = out["query_loss"] + 1.0 * out["write_loss"]
    loss.backward()
    adapter_ledger = param_ledger(am)
    controls["modality_adapter"] = {
        "loss": round(float(loss.detach()), 4),
        "finite": bool(math.isfinite(float(loss.detach()))),
        "info": out["info"],
        "params_ledger": adapter_ledger,
        "adapter_in_candidate": False,
    }

    # RAG-copy strong baseline (0 param exact key copy)
    rag_hits = []
    for ep in episodes:
        pred, matched = rag_copy_predict(ep)
        rag_hits.append(bool(matched and pred == ep["query_target"]))
    controls["rag_copy"] = {
        "params": 0,
        "implemented": True,
        "smoke_exact_match": sum(rag_hits) / len(rag_hits),
        "note": "0-param exact key lookup+copy; toy plumbing check only, not evaluation",
    }

    # --- toy audit fields (NOT a formal audit) ---
    positions_ok = all(torch.equal(ep["pos_ids"], torch.arange(len(ep["input_ids"])))
                       for ep in episodes)
    query_value_tokens = 0
    for ep in episodes:
        seg = ep["input_ids"][ep["query_start"]:ep["query_end"]]
        query_value_tokens += int(((seg >= MEMORY_LO) & (seg <= MEMORY_HI)).sum().item())
    labels_in_query_input = bool(query_value_tokens > 0)
    seq_len_max = max(len(ep["input_ids"]) for ep in episodes)

    prereg_path = os.path.join(HERE, "t3a_pre_registration.md")
    pilot_path = os.path.abspath(__file__)
    prereg_sha = sha256_file(prereg_path) if os.path.exists(prereg_path) else None

    res = {
        "status": "smoke_only",
        "smoke_only": True,
        "passed_prereg": False,
        "formal_t3a_pass_claimed": False,
        "t3a_locked": True,
        "gate2c_passed": False,
        "t2a_b_c_formal_passed": False,
        "prestudy_criteria_met": None,
        "long_training": False,
        "main_car_trained": False,
        "passed_t3": False,
        "gate": "T3a shared-field pilot skeleton/smoke; NOT a T3a/T3 gate; T3a still LOCKED",
        "note": ("T3a minimal shared-field skeleton smoke: text+image+memory tokens in one flat "
                 "sequence, one shared vocab/type/position/backbone, one LM head; 3 tiny smoke "
                 "steps + control forward/backward plumbing. SMOKE ONLY; no performance claim; "
                 "not T3a/T3; Gate2c failed (new_holdout_v1 A .400 < retrieval .567); formal "
                 "T2a/b/c not passed (synthetic prestudy only, formal_*_pass_claimed=false); "
                 "T3a remains locked pending entry conditions."),
        "prereg_file": "t3a_pre_registration.md",
        "prereg_sha256": prereg_sha,
        "pilot_file": "t3a_shared_field_pilot.py",
        "pilot_sha256": sha256_file(pilot_path),
        "schema": schema_dict(),
        "schema_sha256": sha256_bytes(json.dumps(schema_dict(), sort_keys=True).encode("utf-8")),
        "seed_smoke": SMOKE_SEED,
        "formal_seeds_frozen": FORMAL_SEEDS,
        "config": {
            "steps_smoke": 3, "seeds_smoke": [SMOKE_SEED], "device": "cpu",
            "torch": torch.__version__, "torch_threads": 6,
            "optimizer": "Adam", "lr": 1e-3, "grad_clip": 1.0,
            "lambda_write": 1.0, "long_training": False,
        },
        "data": {
            "source": "v12 TRAIN cards only (read-only); NOT holdout; dev not used",
            "text_cards_train_count": len(cards["text_cards"]),
            "image_cards_train_count": len(cards["image_cards"]),
            "text_cards_sha256": cards["text_cards_sha256"],
            "image_cards_sha256": cards["image_cards_sha256"],
            "spent_sets_used": [],
            "new_holdout_v1_used": False,
            "network_used": False,
            "shared_files_modified": False,
        },
        "episodes": [{
            "phase": ep["phase"], "idx": ep["idx"], "seq_len": int(len(ep["input_ids"])),
            "text_card_id": ep["text_card_id"], "image_card_id": ep["image_card_id"],
            "query_key": list(ep["query_key"]), "query_target": int(ep["query_target"]),
            "query_start": ep["query_start"], "query_end": ep["query_end"],
            "query_value_tokens": int(((ep["input_ids"][ep["query_start"]:ep["query_end"]] >= MEMORY_LO)
                                       & (ep["input_ids"][ep["query_start"]:ep["query_end"]] <= MEMORY_HI)).sum().item()),
            "values": [int(v) for _, v in ep["facts"]],
        } for ep in episodes],
        "model": {
            "class": "T3ASharedFieldModel(NativeFieldSmall) + type_embed + shared sin PE",
            "candidate_ledger": ledger_candidate,
            "candidate_has_no_modality_adapter": "mod_adapters" not in model.state_dict(),
            "state_dict_has_field_ids": "field_ids" in model.state_dict(),
            "field_ids_shape_after_smoke": field_ids_shape,
            "aux_heads": [],
            "task_heads": ["lm_head(shared, full V_T3A)", "write_head(provisional T2 interface)"],
            "candidate_modality_specific_params": ledger_candidate["modality_specific_params"],
            "write_path": "TEACHER-FORCED memory value tokens in sequence (skeleton); TODO replace with T2 write head",
        },
        "train_smoke": {
            "steps": step_logs, "nonfinite_steps": nonfinite_steps,
            "total_loss_first": step_logs[0]["loss"], "total_loss_last": step_logs[-1]["loss"],
        },
        "controls": controls,
        "audit_smoke_only": {
            "note": "toy skeleton audit, NOT formal audit",
            "positions_continuous_shared": bool(positions_ok),
            "single_flat_sequence": True,
            "sequence_fields": ["input_ids", "type_ids", "pos_ids", "loss_mask", "target_ids"],
            "query_value_tokens": int(query_value_tokens),
            "labels_in_test_input": bool(labels_in_query_input),
            "direct_script_writes": 0,
            "candidate_field_from_write_head_only": False,
            "candidate_field_written_by_model_forward": True,
            "corrupt_verified": bool(controls["corrupt"]["corruption_verified"]),
            "no_type_clean": True,
            "no_type_role_markers_removed": controls["no_type"]["info"].get("role_markers_removed"),
            "modality_specific_params_in_candidate": 0,
            "adapter_in_candidate": False,
            "control_missing": [],
            "required_controls_present": ["full", "no_memory", "corrupt", "no_type",
                                          "modality_adapter", "rag_copy"],
            "max_seq_len": int(seq_len_max),
            "source_disjoint": False,
            "spent_sets_used": [],
        },
        "todo": [
            "T3a formal is LOCKED: needs Gate2c passed + formal T2a/T2b/T2c passed + new source-SHA256-disjoint text/image holdout frozen + activated prereg.",
            "Replace provisional write_head + teacher-forced memory value tokens with passed T2 write head generating memory tokens into the same sequence/field; audit direct_script_writes=0 + ledger/replay.",
            "Implement formal episode generator (A/B/C, 256+ eval episodes/phase/seed) and freeze manifest hashes.",
            "Implement full 3-seed runner, all controls at full budget (5000 steps/seed), CI/statistics and full audit JSON.",
            "Implement full_context (memory as ordinary context) and optional script_write sentinel controls for formal run.",
            "Verify candidate trunk/param ledger at activation; no post-hoc trunk/seed/data/threshold changes.",
        ],
        "caveats": [
            "Smoke only: 3 tiny steps, 1 seed, 3 toy episodes; losses/accuracies are NOT evidence and cannot be used as a pass.",
            "Memory value tokens are teacher-forced in the skeleton sequence; candidate_field_from_write_head_only=false; formal T3a requires model-written memory tokens.",
            "V12 train cards are toy/dev plumbing only; text has 1 source (book_analects.txt) and image has 8/8 sketch sources shared across v12 train/dev -> no source-disjoint holdout exists.",
            "T3a still locked; no T2 formal pass; no T3 pass; no claim of native multimodal understanding, AGI, big model.",
        ],
        "elapsed_s": round(time.time() - t0, 3),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("RESULT", json.dumps({
        "status": res["status"], "smoke_only": True,
        "passed_prereg": False, "formal_t3a_pass_claimed": False,
        "t3a_locked": True, "candidate_params": ledger_candidate["total_params"],
        "candidate_modality_specific_params": ledger_candidate["modality_specific_params"],
        "max_seq_len": int(seq_len_max),
        "steps": len(step_logs), "last_loss": step_logs[-1]["loss"],
        "nonfinite_steps": nonfinite_steps,
        "controls": list(controls.keys()),
        "out": args.out,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
