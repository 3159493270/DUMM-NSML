# -*- coding: utf-8 -*-
"""One tiny field model consuming the unified sequence (shared token embedding +
modality embedding + one GRU). Smoke only: no training/capability claim."""
import torch
import torch.nn as nn


class FieldModel(nn.Module):
    def __init__(self, vocab_size=1792, num_modalities=7, d=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_modalities = num_modalities
        self.tok = nn.Embedding(vocab_size, d)
        self.mod = nn.Embedding(num_modalities, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.head = nn.Linear(d, vocab_size)
        self.d = d

    def encode(self, token_ids, modality_ids):
        x = self.tok(token_ids) + self.mod(modality_ids)
        y, _ = self.gru(x)
        return y

    def forward(self, token_ids, modality_ids):
        return self.head(self.encode(token_ids, modality_ids))

    def param_count(self):
        return sum(p.numel() for p in self.parameters())
