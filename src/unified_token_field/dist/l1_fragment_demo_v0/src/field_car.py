# -*- coding: utf-8 -*-
"""UnifiedFieldCar: model + field token state together in state_dict.
FieldState buffers (token_ids/modality_ids/field_len) are persistent; no page table.
"""
import torch
import torch.nn as nn

from field import VOCAB_SIZE, MODALITIES
from field_loop import FieldState
from field_v8_train import DynamicGeneralReadModel


class UnifiedFieldCar(nn.Module):
    def __init__(self, d=48, max_len=4096, vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES)):
        super().__init__()
        self.d = int(d)
        self.state = FieldState(max_len=max_len, vocab_size=vocab_size, num_modalities=num_modalities)
        self.model = DynamicGeneralReadModel(d=self.d, vocab_size=vocab_size, num_modalities=num_modalities)

    def load_field(self, field):
        self.state.load_field(field)
        return self

    def logits(self):
        ids, mods = self.state.tensors()
        return self.model(ids.unsqueeze(0), mods.unsqueeze(0))

    def field_len(self):
        return int(self.state.field_len.item())
