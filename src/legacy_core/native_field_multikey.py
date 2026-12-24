# -*- coding: utf-8 -*-
"""native_field_multikey.py: Gate 1b — multi-token key full-field reader."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import native_unified_small as N
import native_unified_dyn as D


class MultiSlotReader(nn.Module):
    def __init__(self, d, key_len=4, score_scale=1.0):
        super().__init__()
        self.key_len = key_len
        self.score_scale = score_scale
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, h, field_ids, embed, query_tokens):
        K = self.key_len
        n = int(field_ids.numel()) // (K + 1)
        if n == 0:
            return torch.zeros_like(h)
        slots = field_ids[:n * (K + 1)].view(n, K + 1)
        keys = embed(slots[:, :K]).mean(dim=1)       # [N,D] mean over K key tokens
        vals = self.v(embed(slots[:, K]))            # [N,D]
        q = embed(query_tokens).mean(dim=0, keepdim=True)  # [1,D]
        scores = (q @ keys.t()) * self.score_scale / math.sqrt(q.shape[-1])
        attn = torch.softmax(scores, dim=-1)
        return self.out(attn @ vals)


class FieldDynMultiKey(D.NativeFieldDyn):
    def __init__(self, key_len=4, score_scale=1.0):
        super().__init__()
        self.key_len = key_len
        self.score_scale = score_scale
        self.slot_reader = MultiSlotReader(D.D, key_len, score_scale)

    def _ctx(self, mem_on=True):
        if not mem_on:
            return torch.zeros(0, dtype=torch.long)
        return self.field_ids                      # full field, no 64 cap

    def complete(self, prompt_ids, n=80, temp=0.8, gen=None):
        """Full-field generation path (no last-64 slice). Note: this still uses
        the GRU `_op` over the full field, not the slot reader; slot-reader
        generation remains future work (T2/Gate 2c)."""
        self.field_ids = torch.cat([self.field_ids, prompt_ids], 0)
        out = [int(x) for x in prompt_ids]
        with torch.no_grad():
            for _ in range(n):
                ctx = self._ctx()
                logits = self._op(ctx)[-1]
                nxt = int(torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=gen))
                self.field_ids = torch.cat([self.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
                out.append(nxt)
        return out

    def _op_multi(self, inp, mem_on=True, use_slots=True):
        h, _ = self.gru(self.embed(inp)[None])
        h = h[0]
        if use_slots and mem_on and self.field_ids.numel() >= self.key_len + 1:
            h = h + self.slot_reader(h, self.field_ids, self.embed, inp)
        pre = h @ self.dyn_in.t()
        act = F.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + (act @ self.dyn_out.t())
        return self.head(h2)
