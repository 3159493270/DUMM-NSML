# -*- coding: utf-8 -*-
"""unified_field_v2.py: minimal internal TokenField with prompt tokens themselves in the field.
No external mean-key, no keys/values table, no training. Write/read inside forward; params frozen.
Pre-registered: DLMPA-TokenFieldV2-预注册-20261221.md. Probe only; not understanding/AGI."""
import hashlib, json, os, sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "unified_field_v2_results.json")
SUN = os.path.join(HERE, "sun_emoji.png")
THRESH, D, V = 150, 32, 32
PAD, B0, B1, ZHE, SHI, TAI, YANG, YUE, LIANG = 0, 1, 2, 3, 4, 5, 6, 7, 8
PROMPT = {"这是太阳": [ZHE, SHI, TAI, YANG], "太阳": [TAI, YANG],
          "这是月亮": [ZHE, SHI, YUE, LIANG], "月亮": [YUE, LIANG]}
ROLE_PROMPT, ROLE_MEDIA, ROLE_QUERY = 0, 1, 2


def bits_from(path):
    a = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float32)
    return torch.tensor((a < THRESH).astype(np.int64).flatten())


def h(ts):
    m = hashlib.sha256()
    for t in ts:
        a = t.detach().cpu().contiguous().numpy() if torch.is_tensor(t) else np.asarray(t)
        m.update(a.tobytes())
    return m.hexdigest()[:16]


class FieldV2(nn.Module):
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
    def _append(self, tokens, roles, groups):
        n = tokens.shape[0]
        self.field_tokens = torch.cat([self.field_tokens, tokens], 0)
        self.field_roles = torch.cat([self.field_roles, roles], 0)
        self.field_groups = torch.cat([self.field_groups, groups], 0)
        self.field_active = torch.cat([self.field_active, torch.ones(n, dtype=torch.bool)], 0)
    @torch.no_grad()
    def _write(self, prompt_ids, bits):
        p = self.embed(torch.tensor(prompt_ids, dtype=torch.long))          # prompt tokens themselves
        v = self.embed(bits.long().clamp(0, 1) + 1)                       # media bit tokens
        g = self.next_group; self.next_group += 1
        self._append(p, torch.full((p.shape[0],), ROLE_PROMPT, dtype=torch.long), torch.full((p.shape[0],), g, dtype=torch.long))
        self._append(v, torch.full((v.shape[0],), ROLE_MEDIA, dtype=torch.long), torch.full((v.shape[0],), g, dtype=torch.long))
        return g
    @torch.no_grad()
    def forward(self, prompt_ids, write_bits=None, mem_on=True):
        if write_bits is not None:
            self._write(prompt_ids, write_bits)
        if not mem_on or self.field_tokens.shape[0] == 0:
            return torch.zeros(1024, 2), {"sim_max": 0.0, "read": False, "query_in_field": False}
        # query prompt tokens also enter the same field, then read from field (no external mean-key)
        qids = torch.tensor(prompt_ids, dtype=torch.long)
        q = self.embed(qids)
        self._append(q, torch.full((q.shape[0],), ROLE_QUERY, dtype=torch.long), torch.full((q.shape[0],), -1, dtype=torch.long))
        q_field = self.field_tokens[-q.shape[0]:]                        # query tokens read back from field
        pm = self.field_roles == ROLE_PROMPT
        pg = self.field_groups[pm]; pt = self.field_tokens[pm]
        groups = sorted(set(int(x) for x in pg.tolist()))
        best_g, best_sim = None, -1e9
        for g in groups:
            mat = pt[pg == g]                                            # prompt tokens of this memory
            sim = float((q_field @ mat.t()) .mean() / (D ** 0.5))        # all tokens are in field
            if sim > best_sim: best_sim, best_g = sim, g
        mm = (self.field_roles == ROLE_MEDIA) & (self.field_groups == best_g)
        vals = self.field_tokens[mm]
        be = self.embed(torch.tensor([B0, B1], dtype=torch.long))
        logits = (vals @ be.t()) / (D ** 0.5)
        return logits, {"sim_max": round(best_sim, 4), "read": True, "group": best_g,
                        "query_in_field": True, "field_tokens": self.field_size()}


def acc(logits, target):
    return round(float((logits.argmax(-1) == target).float().mean()), 4)


def main():
    sun = bits_from(SUN); m = FieldV2(); params = [m.embed.weight]
    p0 = h(params); f0 = h([m.field_tokens, m.field_roles, m.field_groups])
    before = {}
    for n, ids in PROMPT.items():
        with torch.no_grad():
            lg, info = m.forward(ids, mem_on=False)
        before[n] = {"bit_acc": acc(lg, sun), "read": info["read"]}
    with torch.no_grad():
        m.forward(PROMPT["这是太阳"], write_bits=sun)
    p1 = h(params); f1 = h([m.field_tokens, m.field_roles, m.field_groups])
    write_field_size = m.field_size()
    after = {}
    for n, ids in PROMPT.items():
        with torch.no_grad():
            lg, info = m.forward(ids, mem_on=True)
            off, _ = m.forward(ids, mem_on=False)
        after[n] = {"bit_acc": acc(lg, sun), "sim_max": info["sim_max"], "read": info["read"],
                    "query_in_field": info.get("query_in_field"), "memoff_bit_acc": acc(off, sun)}
    roles = m.field_roles
    res = {"note": "V2: prompt token embeddings and query tokens are in the same field_tokens; no external mean-key; no keys/values table; no training; params frozen",
           "pre_registration": "DLMPA-TokenFieldV2-预注册-20261221.md",
           "sun_ink_bits": int(sun.sum()), "sun_image": SUN,
           "before": {"field_tokens": 0, "field_hash": f0, "param_hash": p0},
           "write": {"prompt": "这是太阳", "field_tokens_after_write": write_field_size,
                     "prompt_tokens_in_field": int((roles == ROLE_PROMPT).sum()),
                     "media_tokens_in_field": int((roles == ROLE_MEDIA).sum()),
                     "param_unchanged": p0 == p1, "field_changed": f0 != f1,
                     "state_dict_keys": [k for k in m.state_dict().keys() if k.startswith("field")],
                     "state_dict_has_keys_values": bool(("keys" in m.state_dict()) or ("values" in m.state_dict())),
                     "field_hash_after_write": f1},
           "read_before": before, "read_after": after,
           "field_tokens_after_reads": m.field_size(),
           "role_counts_after": {"prompt": int((roles == ROLE_PROMPT).sum()),
                                  "media": int((roles == ROLE_MEDIA).sum()),
                                  "query": int((roles == ROLE_QUERY).sum())},
           "param_hash_after": h(params)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
