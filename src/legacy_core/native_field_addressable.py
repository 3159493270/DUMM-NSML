# -*- coding: utf-8 -*-
"""native_field_addressable.py: R0-new — add an addressable field reader to NativeFieldDyn.
field_ids are stored as key/value slot pairs [k,v,k,v,...]; the reader cross-attends from
the query hidden to slot keys and reads slot values (full field, not last-64 tail).
Old GRU/_op path is kept unchanged; _op_slots is the new addressable read path.
No comment writes."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import native_unified_small as N
import native_unified_dyn as D


class FieldSlotReader(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, h, field_ids, embed, query_token=None):
        n = int(field_ids.numel()) // 2
        if n == 0:
            return torch.zeros_like(h)
        pairs = field_ids[:2 * n].view(n, 2)
        # content-addressed read: query token embedding vs field key embeddings
        keys = embed(pairs[:, 0])            # [N,D] full field keys
        vals = self.v(embed(pairs[:, 1]))    # [N,D] full field values
        q = embed(query_token) if query_token is not None else self.q(h)  # [1,L]
        scores = (q @ keys.t()) / math.sqrt(q.shape[-1])
        attn = torch.softmax(scores, dim=-1)
        return self.out(attn @ vals)


class FieldDynAddressable(D.NativeFieldDyn):
    """Same NativeFieldDyn car; add full-field key/value slot reader.
    New-car rule: no artificial 64-token read cap. `_ctx()` returns the full field;
    `complete()` does not slice the field to last CONTEXT tokens."""
    def __init__(self):
        super().__init__()
        self.slot_reader = FieldSlotReader(D.D)

    def _ctx(self, mem_on=True):
        if not mem_on:
            return torch.zeros(0, dtype=torch.long)
        # full internal field; old NativeFieldDyn's last-64 tail is historical only
        return self.field_ids

    def complete(self, prompt_ids, n=80, temp=0.8, gen=None):
        self.field_ids = torch.cat([self.field_ids, torch.tensor(prompt_ids, dtype=torch.long)], 0)
        out = [int(x) for x in prompt_ids]
        with torch.no_grad():
            for _ in range(n):
                logits = self._op(self._ctx())[-1]  # full field, no [-64:]
                nxt = int(torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=gen))
                self.field_ids = torch.cat([self.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
                out.append(nxt)
        return out

    def _op_slots(self, inp, mem_on=True, use_slots=True):
        # same GRU/dynamic/head path, plus full-field slot read
        h, _ = self.gru(self.embed(inp)[None])
        h = h[0]
        if use_slots and mem_on and self.field_ids.numel() >= 2:
            qtok = inp[-1:]  # raw token id; reader embeds it as the content query
            h = h + self.slot_reader(h, self.field_ids, self.embed, qtok)
        pre = h @ self.dyn_in.t()
        act = F.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + (act @ self.dyn_out.t())
        return self.head(h2)


def load_addressable(path=None, strict=False):
    m = FieldDynAddressable()
    if path:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        st = ck.get("model", ck)
        # resize dynamic params/buffers if checkpoint has grown (same as T.load_dyn)
        h = int(st["dyn_in"].shape[0])
        with torch.no_grad():
            m.dyn_in = nn.Parameter(torch.empty(h, N.D))
            m.dyn_out = nn.Parameter(torch.empty(N.D, h))
            m.dyn_active = torch.zeros(h, dtype=torch.bool)
            m.dyn_usage = torch.zeros(h)
            if "field_ids" in st:
                m.field_ids = torch.zeros_like(st["field_ids"])
        m.load_state_dict(st, strict=strict)
    return m
