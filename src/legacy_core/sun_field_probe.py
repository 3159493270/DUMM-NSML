# -*- coding: utf-8 -*-
"""sun_field_probe.py: no training. Show sun image, say '这是太阳', inspect internal TokenField changes/read.
Uses UnifiedFieldCat-style internal TokenField; params frozen; write inside forward; no optimizer.
Pre-registered: DLMPA-SunProbe-预注册-20261221.md. Observation only; not understanding/AGI."""
import hashlib, json, os, sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SUN = os.path.join(HERE, "sun_emoji.png")
OUT = os.path.join(HERE, "sun_field_probe_results.json")
THRESH = 150; D = 32; V = 32
# tokens
PAD, B0, B1, ZHE, SHI, TAI, YANG, YUE, LIANG = 0, 1, 2, 3, 4, 5, 6, 7, 8
WORD = {"这": ZHE, "是": SHI, "太": TAI, "阳": YANG, "月": YUE, "亮": LIANG}
PROMPT = {"这是太阳": [ZHE, SHI, TAI, YANG], "太阳": [TAI, YANG],
          "这是月亮": [ZHE, SHI, YUE, LIANG], "月亮": [YUE, LIANG]}
ROLE_KEY, ROLE_VAL = 0, 1


def bits_from(path):
    im = Image.open(path).convert("L").resize((32, 32), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    b = torch.tensor((a < THRESH).astype(np.int64).flatten())
    return b


def h(ts):
    m = hashlib.sha256()
    for t in ts:
        a = t.detach().cpu().contiguous().numpy() if torch.is_tensor(t) else np.asarray(t)
        m.update(a.tobytes())
    return m.hexdigest()[:16]


class FieldProbe(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(20261221)
        self.embed = nn.Embedding(V, D)
        with torch.no_grad(): self.embed.weight[:] = torch.randn(V, D) * 0.5
        self.embed.weight.requires_grad_(False)
        self.register_buffer("field_tokens", torch.zeros(0, D))
        self.register_buffer("field_roles", torch.zeros(0, dtype=torch.long))
        self.register_buffer("field_groups", torch.zeros(0, dtype=torch.long))
        self.register_buffer("field_active", torch.zeros(0, dtype=torch.bool))
        self.next_group = 0
    def field_size(self): return int(self.field_tokens.shape[0])
    @torch.no_grad()
    def _write(self, prompt_ids, bits):
        p = self.embed(torch.tensor(prompt_ids, dtype=torch.long))
        key = p.mean(0, keepdim=True)
        vals = self.embed(bits.long().clamp(0, 1) + 1)
        g = self.next_group
        n = 1 + vals.shape[0]
        self.field_tokens = torch.cat([self.field_tokens, torch.cat([key, vals], 0)], 0)
        self.field_roles = torch.cat([self.field_roles, torch.cat([torch.tensor([ROLE_KEY]), torch.full((vals.shape[0],), ROLE_VAL)], 0)], 0)
        self.field_groups = torch.cat([self.field_groups, torch.full((n,), g, dtype=torch.long)], 0)
        self.field_active = torch.cat([self.field_active, torch.ones(n, dtype=torch.bool)], 0)
        self.next_group += 1
    @torch.no_grad()
    def forward(self, prompt_ids, write_bits=None, mem_on=True):
        if write_bits is not None:
            self._write(prompt_ids, write_bits)
        if not mem_on or self.field_tokens.shape[0] == 0:
            return torch.zeros(1024, 2), {"sim_max": 0.0, "read": False}
        q = self.embed(torch.tensor(prompt_ids, dtype=torch.long)).mean(0)
        km = self.field_roles == ROLE_KEY
        keys = self.field_tokens[km]; kg = self.field_groups[km]
        sim = (q @ keys.t()) / (D ** 0.5)
        best = int(torch.argmax(sim).item())
        group = int(kg[best].item())
        vm = (self.field_roles == ROLE_VAL) & (self.field_groups == group)
        vals = self.field_tokens[vm]
        be = self.embed(torch.tensor([B0, B1], dtype=torch.long))
        logits = (vals @ be.t()) / (D ** 0.5)
        return logits, {"sim_max": round(float(sim[best]), 4), "read": True,
                        "sims": [round(float(s), 4) for s in sim.tolist()], "group": group}


def acc(logits, target):
    return round(float((logits.argmax(-1) == target).float().mean()), 4)


def main():
    sun = bits_from(SUN)
    m = FieldProbe()
    params = [m.embed.weight]
    p0 = h(params); f0 = h([m.field_tokens, m.field_roles, m.field_groups, m.field_active])
    sd0 = "field_tokens" in m.state_dict()
    r_before = {}
    with torch.no_grad():
        for name, ids in PROMPT.items():
            lg, info = m.forward(ids, mem_on=True)
            r_before[name] = {"bit_acc": acc(lg, sun), "sim_max": info["sim_max"], "read": info["read"]}
    # say "这是太阳" + show sun: write inside forward (no training)
    with torch.no_grad():
        lg1, info1 = m.forward(PROMPT["这是太阳"], write_bits=sun)
    p1 = h(params); f1 = h([m.field_tokens, m.field_roles, m.field_groups, m.field_active])
    after = {}
    with torch.no_grad():
        for name, ids in PROMPT.items():
            lg, info = m.forward(ids, mem_on=True)
            after[name] = {"bit_acc": acc(lg, sun), "sim_max": info["sim_max"], "read": info["read"],
                           "sims": info.get("sims")}
            if name == "这是太阳":
                off, _ = m.forward(ids, mem_on=False)
                after[name]["memoff_bit_acc"] = acc(off, sun)
    # field inspect: key norm / value bit distribution
    km = m.field_roles == ROLE_KEY; vm = m.field_roles == ROLE_VAL
    key_norm = round(float(m.field_tokens[km].norm()), 4)
    val_bits = after["这是太阳"]["bit_acc"]
    res = {"note": "no training; show sun image + say 这是太阳; internal TokenField write inside forward; params frozen; observation only",
           "pre_registration": "DLMPA-SunProbe-预注册-20261221.md",
           "sun_ink_bits": int(sun.sum().item()), "sun_image": SUN,
           "before": {"field_tokens": 0, "field_hash": f0, "param_hash": p0, "state_dict_has_field_tokens": sd0},
           "write": {"prompt": "这是太阳", "field_tokens_after": m.field_size(),
                     "field_hash_after": f1, "param_hash_after": p1,
                     "param_unchanged": p0 == p1, "field_changed": f0 != f1,
                     "state_dict_has_field_tokens": "field_tokens" in m.state_dict(),
                     "state_dict_field_shape": list(m.state_dict()["field_tokens"].shape),
                     "key_norm": key_norm},
           "read_before": r_before, "read_after": after}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
