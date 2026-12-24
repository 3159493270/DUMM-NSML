# -*- coding: utf-8 -*-
"""native_gpu_compat.py: DirectML-compatible manual GRU (PyTorch's fused GRU is not
supported on the DirectML backend on this machine). Same param names as nn.GRU so
CPU checkpoints load unchanged; patch_gru(model) swaps self.gru in place."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ManualGRU(nn.Module):
    def __init__(self, input_size, hidden_size, batch_first=True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.batch_first = batch_first
        self.weight_ih_l0 = nn.Parameter(torch.empty(3 * hidden_size, input_size))
        self.weight_hh_l0 = nn.Parameter(torch.empty(3 * hidden_size, hidden_size))
        self.bias_ih_l0 = nn.Parameter(torch.empty(3 * hidden_size))
        self.bias_hh_l0 = nn.Parameter(torch.empty(3 * hidden_size))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / (self.hidden_size ** 0.5)
        for p in self.parameters():
            nn.init.uniform_(p, -stdv, stdv)

    @classmethod
    def from_gru(cls, gru):
        m = cls(gru.input_size, gru.hidden_size, gru.batch_first)
        m.weight_ih_l0 = nn.Parameter(gru.weight_ih_l0.detach().clone())
        m.weight_hh_l0 = nn.Parameter(gru.weight_hh_l0.detach().clone())
        m.bias_ih_l0 = nn.Parameter(gru.bias_ih_l0.detach().clone())
        m.bias_hh_l0 = nn.Parameter(gru.bias_hh_l0.detach().clone())
        return m

    def forward(self, x, hx=None):
        was_unbatched = x.dim() == 2
        if was_unbatched:
            x = x.unsqueeze(0)
        if not self.batch_first:
            x = x.transpose(0, 1)
        B, L, _ = x.shape
        H = self.hidden_size
        if hx is None:
            h = x.new_zeros((B, H))
        else:
            h = hx[-1]
            if h.dim() == 3:
                h = h[-1]
        outs = []
        for t in range(L):
            gi = F.linear(x[:, t], self.weight_ih_l0, self.bias_ih_l0)
            gh = F.linear(h, self.weight_hh_l0, self.bias_hh_l0)
            r = torch.sigmoid(gi[:, :H] + gh[:, :H])
            z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
            n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            h = (1 - z) * n + z * h
            outs.append(h)
        out = torch.stack(outs, dim=1)
        if not self.batch_first:
            out = out.transpose(0, 1)
        if was_unbatched:
            out = out.squeeze(0)
        return out, h.unsqueeze(0)


def patch_gru(model):
    """Replace model.gru (nn.GRU) with ManualGRU; return model. Param names unchanged."""
    if isinstance(getattr(model, "gru", None), nn.GRU):
        model.gru = ManualGRU.from_gru(model.gru)
    return model


def get_device(name="cpu"):
    if name == "dml":
        import torch_directml
        return torch_directml.device(0)
    return torch.device("cpu")
