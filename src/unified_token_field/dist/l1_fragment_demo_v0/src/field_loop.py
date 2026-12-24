# -*- coding: utf-8 -*-
"""Minimal unified-field loop: read from the same field, differentiable write head
(token logits + gate), commit append to the same field, state in state_dict.

Prototype only: random init, no training, no capability/truth claim; no 8-token page.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from field import (UnifiedTokenField, FieldToken, VOCAB_SIZE, MODALITIES, MODALITY_IDS, STRIDE)
from field_model import FieldModel


class FieldState(nn.Module):
    """The field's token state stored as persistent buffers -> state_dict."""
    def __init__(self, max_len=4096, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES)):
        super().__init__()
        self.max_len = int(max_len); self.vocab_size = int(vocab_size); self.num_modalities = int(num_modalities)
        self.register_buffer("token_ids", torch.full((self.max_len,), -1, dtype=torch.long))
        self.register_buffer("modality_ids", torch.full((self.max_len,), -1, dtype=torch.long))
        self.register_buffer("field_len", torch.zeros(1, dtype=torch.long))

    def load_field(self, field: UnifiedTokenField):
        n = len(field.tokens)
        if n > self.max_len: raise ValueError("field too long")
        self.token_ids.fill_(-1); self.modality_ids.fill_(-1)
        if n:
            self.token_ids[:n] = torch.tensor(field.token_ids(), dtype=torch.long)
            self.modality_ids[:n] = torch.tensor(field.modality_ids(), dtype=torch.long)
        self.field_len[0] = n

    def tensors(self):
        n = int(self.field_len.item())
        return self.token_ids[:n], self.modality_ids[:n]

    def append(self, token_id: int, modality_id: int = None):
        n = int(self.field_len.item())
        if n >= self.max_len: raise ValueError("field full")
        tid = int(token_id)
        mid = int(tid // STRIDE) if modality_id is None else int(modality_id)
        if not (0 <= tid < self.vocab_size): raise ValueError("token id out of range")
        if not (0 <= mid < self.num_modalities): raise ValueError("modality id out of range")
        self.token_ids[n] = tid; self.modality_ids[n] = mid; self.field_len[0] = n + 1
        return tid

    def to_field(self):
        fld = UnifiedTokenField()
        n = int(self.field_len.item())
        for i in range(n):
            tid = int(self.token_ids[i]); mid = int(self.modality_ids[i])
            fld.tokens.append(FieldToken(tid, MODALITIES[mid], mid, "field", tid % STRIDE, i))
        fld.assert_unified(); return fld


class FieldLoop(nn.Module):
    def __init__(self, d=48, max_len=4096, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), model=None):
        super().__init__()
        self.d = int(d); self.vocab_size = int(vocab_size); self.num_modalities = int(num_modalities)
        self.model = model if model is not None else FieldModel(vocab_size=self.vocab_size,
                                                                 num_modalities=self.num_modalities, d=self.d)
        self.state = FieldState(max_len=max_len, vocab_size=self.vocab_size, num_modalities=self.num_modalities)
        self.read_q = nn.Linear(self.d, self.d)
        self.read_k = nn.Linear(self.d, self.d)
        self.read_v = nn.Linear(self.d, self.d)
        # differentiable write head + gate; no hand-written rule for token choice
        self.write_head = nn.Linear(self.d, self.vocab_size)
        self.write_gate = nn.Linear(self.d, 1)
        # dynamic synaptic matrices: fast online / slow replay; stored in state_dict
        self.register_buffer("fast", torch.zeros(self.d, self.d))
        self.register_buffer("slow", torch.zeros(self.d, self.d))

    def load_field(self, field):
        self.state.load_field(field)
        return self

    def hidden(self):
        ids, mods = self.state.tensors()
        if len(ids) == 0: raise ValueError("empty field")
        y = self.model.encode(ids.unsqueeze(0), mods.unsqueeze(0))  # [1,L,d]
        y = y[0]
        # dynamic synapses modulate the same field hidden states
        return y + torch.matmul(y, self.fast) + torch.matmul(y, self.slow)

    def fast_update(self, decay=0.99, lr=0.01):
        """Online fast synaptic update: decay + Hebbian outer product of last hidden."""
        with torch.no_grad():
            h = self.hidden()[-1].detach()
            self.fast.mul_(decay).add_(torch.outer(h, h), alpha=lr)
            return float(self.fast.norm())

    def slow_replay(self, replay_lr=0.01):
        """Slow replay/consolidation step; only slow changes, fast stays untouched."""
        with torch.no_grad():
            h = self.hidden()[-1].detach()
            self.slow.mul_(1.0 - replay_lr).add_(torch.outer(h, h), alpha=replay_lr)
            return float(self.slow.norm())

    def read(self):
        """Operator ①-read prototype: attention over the same field tokens."""
        y = self.hidden()
        q = self.read_q(y[-1:])            # [1,d]
        k = self.read_k(y)                 # [L,d]
        v = self.read_v(y)                 # [L,d]
        scores = torch.matmul(q, k.t()) / (self.d ** 0.5)
        attn = F.softmax(scores, dim=-1)    # [1,L]
        r = torch.matmul(attn, v)           # [1,d]
        return r[0], attn[0]

    def propose_write(self):
        """Operator ②-write prototype: differentiable token logits + gate."""
        y = self.hidden()
        last = y[-1]
        logits = self.write_head(last)      # [vocab]
        gate = torch.sigmoid(self.write_gate(last)).squeeze(0)  # scalar
        conf = F.softmax(logits, dim=-1).max()
        return logits, gate, conf

    def commit_write(self, token_id, threshold=0.0, gate=None, conf=None):
        """Discrete commit after the differentiable proposal; appends to same field."""
        if token_id is None:
            logits = self.write_head(self.hidden()[-1])
            tid = int(logits.argmax().item())
        else:
            tid = int(token_id)
        if gate is None or conf is None:
            logits, gate, conf = self.propose_write()
            if token_id is None:
                tid = int(logits.argmax().item())
        ok = bool(float(gate) >= threshold and float(conf) >= threshold)
        if ok:
            self.state.append(tid)
        return {"written": ok, "token_id": tid if ok else None,
                "gate": float(gate), "confidence": float(conf),
                "threshold": float(threshold), "field_len": int(self.state.field_len.item())}
