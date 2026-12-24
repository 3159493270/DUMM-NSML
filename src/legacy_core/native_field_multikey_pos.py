# -*- coding: utf-8 -*-
"""native_field_multikey_pos.py: Gate 2b — position-aware GRU key encoder
for 32-token real textbook question byte keys; full-field reader."""
import math
import torch
import torch.nn as nn

import native_unified_dyn as D


class PosMultiSlotReader(nn.Module):
    def __init__(self, d, key_len=32):
        super().__init__()
        self.key_len = key_len
        self.key_gru = nn.GRU(d, d, batch_first=True)
        self.query_gru = nn.GRU(d, d, batch_first=True)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, h, field_ids, embed, query_tokens):
        K = self.key_len
        n = int(field_ids.numel()) // (K + 1)
        if n == 0:
            return torch.zeros_like(h)
        slots = field_ids[:n * (K + 1)].view(n, K + 1)
        kseq = embed(slots[:, :K])              # [n,K,D]
        _, khn = self.key_gru(kseq)
        keys = khn[-1]                          # [n,D]
        vals = self.v(embed(slots[:, K]))
        qseq = embed(query_tokens).view(1, K, -1)
        _, qhn = self.query_gru(qseq)
        q = qhn[-1]
        scores = (q @ keys.t()) / math.sqrt(q.shape[-1])
        attn = torch.softmax(scores, dim=-1)
        return self.out(attn @ vals)


class FieldDynMultiKeyPos(D.NativeFieldDyn):
    def __init__(self, key_len=32):
        super().__init__()
        self.key_len = key_len
        self.slot_reader = PosMultiSlotReader(D.D, key_len)

    def _ctx(self, mem_on=True):
        if not mem_on:
            return torch.zeros(0, dtype=torch.long)
        return self.field_ids

    def _op_multi(self, inp, mem_on=True, use_slots=True):
        h, _ = self.gru(self.embed(inp)[None])
        h = h[0]
        if use_slots and mem_on and self.field_ids.numel() >= self.key_len + 1:
            h = h + self.slot_reader(h, self.field_ids, self.embed, inp)
        pre = h @ self.dyn_in.t()
        act = torch.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + (act @ self.dyn_out.t())
        return self.head(h2)
