# -*- coding: utf-8 -*-
"""Debug the addressable slot reader: fixed mapping vs random mapping."""
import torch, torch.nn.functional as F
from native_field_addressable import FieldDynAddressable
from native_unified_small import D

N = 128
torch.manual_seed(1)
m = FieldDynAddressable(); m.train()
opt = torch.optim.Adam(m.parameters(), lr=3e-3)
keys = torch.arange(N)
vals = torch.randperm(N) + N
field = torch.stack([keys, vals], 1).reshape(-1)

def one(qi, field):
    m.field_ids = field
    lg = m._op_slots(torch.tensor([int(qi)]), True, True)[-1]
    target = int(vals[int(qi)] - N)
    return F.cross_entropy(lg[N:2*N][None], torch.tensor([target]))

print("params", sum(p.numel() for p in m.parameters()))
for phase in ("fixed", "random"):
    losses = []
    for step in range(200):
        if phase == "random" and step % 1 == 0:
            vals = torch.randperm(N) + N
            field = torch.stack([keys, vals], 1).reshape(-1)
        qi = int(torch.randint(0, N, (1,)))
        loss = one(qi, field)
        opt.zero_grad(); loss.backward()
        if step == 0:
            print(phase, "grads", {n: round(float(p.grad.norm()), 4) for n, p in [(n, p) for n, p in m.named_parameters() if p.grad is not None][:8]})
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
    print(phase, "loss 0/50/100/199", losses[0], sum(losses[:50])/50, sum(losses[100:150])/50, losses[-1])
