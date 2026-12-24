# -*- coding: utf-8 -*-
"""native_field_tf.py — operator-2 (backbone) variant: small causal Transformer.

Loop L6 / W-O2. Standalone, importable class implementing the backbone already
validated in the O2 pilot (`loop_L0_O2_op2.py`, kinds "tf1"/"tf2"):
  - 1 or 2 layers of `nn.TransformerEncoderLayer` (d_model=D=128, nhead=4,
    dim_feedforward=128, dropout=0.0, batch_first=True), causal mask +
    sinusoidal positional encoding; the GRU backbone is removed.
  - Interface compatible with `FieldDynMultiKey` in `native_field_multikey.py`:
      * inherits `native_unified_dyn.NativeFieldDyn` (embed / dyn_in / dyn_out /
        head / field_ids / dyn_active / dyn_usage / dyn_step buffers)
      * `slot_reader = MultiSlotReader(D.D, key_len, score_scale)` (score_scale kept)
      * `_ctx(mem_on=True)` returns the FULL field (no 64-token cap)
      * `_op(inp)` and `_op_multi(inp, mem_on=True, use_slots=True)`
      * `complete(prompt_ids, n, temp, gen)` full-field generation (same as
        FieldDynMultiKey; note it still uses the backbone `_op`, not the slot reader)
      * `state_dict()` contains embed.*, dyn_in, dyn_out, head.*, field_ids,
        dyn_active, dyn_usage, dyn_step, slot_reader.*, tf.* — and NO gru.* key.
  - Construction RNG order mirrors the O2 pilot exactly:
        super() -> slot_reader -> (self.gru = None) -> tf
    so with the same torch.manual_seed the shared weights and the transformer
    weights match `loop_L0_O2_op2.Op2Model("tf1"/"tf2")` bit-for-bit.

Does NOT modify any shared native_* file. Does NOT train the main car.
NOT a Gate pass. This class alone establishes no performance gain.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import native_unified_dyn as D
from native_field_multikey import MultiSlotReader

NHEAD = 4
FF = 128
_PE_CACHE = {}
_MASK_CACHE = {}


def _sin_pe(L, d, device):
    """Sinusoidal positional encoding [L, d] (cached, same formula as O2 pilot)."""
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


def _causal_mask(L, device):
    """Additive causal mask [L, L]; upper triangle = -inf (same as O2 pilot)."""
    key = (L, str(device))
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = torch.triu(
            torch.full((L, L), float("-inf"), device=device), diagonal=1)
    return _MASK_CACHE[key]


class FieldDynMultiKeyTF(D.NativeFieldDyn):
    """FieldDynMultiKey-compatible model whose operator-2 backbone is a small
    causal Transformer (D=128, heads=4, ff=128, causal + sinusoidal PE).

    Args:
        n_layers: 1 -> "tf1" (207,877 params at key_len=32, score_scale=4.0),
                  2 -> "tf2" (307,461 params at key_len=32, score_scale=4.0).
        key_len:  slot key length (defaults match FieldDynMultiKey: 4).
        score_scale: slot-reader attention scale (kept & forwarded to
                     MultiSlotReader; defaults match FieldDynMultiKey: 1.0).
    """

    def __init__(self, n_layers=1, key_len=4, score_scale=1.0):
        n_layers = int(n_layers)
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        super().__init__()
        self.n_layers = n_layers
        self.key_len = key_len
        self.score_scale = score_scale
        self.slot_reader = MultiSlotReader(D.D, key_len, score_scale)
        # GRU backbone replaced by the transformer; setting it to None keeps
        # the construction RNG stream identical to the O2 pilot variants.
        self.gru = None
        self.tf = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=D.D, nhead=NHEAD,
                                       dim_feedforward=FF, dropout=0.0,
                                       batch_first=True),
            num_layers=n_layers, enable_nested_tensor=False)

    @property
    def kind(self):
        return f"tf{self.n_layers}"

    # ---- operator-2 backbone -------------------------------------------
    def _backbone_h(self, inp):
        x = self.embed(inp)                                  # [L, D]
        L = x.shape[0]
        xin = (x + _sin_pe(L, D.D, x.device))[None]          # [1, L, D]
        return self.tf(xin, mask=_causal_mask(L, x.device))[0]

    # ---- unified field reader interface (mirrors FieldDynMultiKey) -----
    def _ctx(self, mem_on=True):
        """Full-field context (no 64 cap), same contract as FieldDynMultiKey."""
        if not mem_on:
            return torch.zeros(0, dtype=torch.long)
        return self.field_ids

    def _op(self, inp):
        h = self._backbone_h(inp)
        pre = h @ self.dyn_in.t()
        act = F.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + act @ self.dyn_out.t()
        return self.head(h2)

    def _op_multi(self, inp, mem_on=True, use_slots=True):
        h = self._backbone_h(inp)
        if use_slots and mem_on and self.field_ids.numel() >= self.key_len + 1:
            h = h + self.slot_reader(h, self.field_ids, self.embed, inp)
        pre = h @ self.dyn_in.t()
        act = F.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + act @ self.dyn_out.t()
        return self.head(h2)

    def complete(self, prompt_ids, n=80, temp=0.8, gen=None):
        """Full-field generation path (mirrors FieldDynMultiKey.complete)."""
        self.field_ids = torch.cat([self.field_ids, prompt_ids], 0)
        out = [int(x) for x in prompt_ids]
        with torch.no_grad():
            for _ in range(n):
                ctx = self._ctx()
                logits = self._op(ctx)[-1]
                nxt = int(torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=gen))
                self.field_ids = torch.cat(
                    [self.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
                out.append(nxt)
        return out


# Convenience alias with an explicit "native" name.
NativeFieldTF = FieldDynMultiKeyTF
