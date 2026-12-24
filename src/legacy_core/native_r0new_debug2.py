# -*- coding: utf-8 -*-
"""Debug2: can the addressable slot reader fit one fixed query/mapping at all?"""
import torch, torch.nn.functional as F
from native_field_addressable import FieldDynAddressable
N = 128
torch.manual_seed(2)
m = FieldDynAddressable(); m.train()
opt = torch.optim.Adam(m.parameters(), lr=3e-3)
keys = torch.arange(N); vals = torch.randperm(N) + N
field = torch.stack([keys, vals], 1).reshape(-1)
qi = 37
target = int(vals[qi] - N)
m.field_ids = field
for step in range(400):
    lg = m._op_slots(torch.tensor([qi]), True, True)[-1]
    loss = F.cross_entropy(lg[N:2*N][None], torch.tensor([target]))
    opt.zero_grad(); loss.backward()
    if step % 100 == 0:
        print(step, round(float(loss), 4), "reader_grad", round(float(m.slot_reader.q.weight.grad.norm()), 4), round(float(m.slot_reader.v.weight.grad.norm()), 4), flush=True)
    opt.step()
print("final loss", round(float(loss), 4), "pred", int(torch.argmax(lg[N:2*N])), "target", target)
with torch.no_grad():
    m.field_ids = field
    lg2 = m._op_slots(torch.tensor([qi]), True, False)[-1]
    print("no_slot pred", int(torch.argmax(lg2[N:2*N])), "loss", round(float(F.cross_entropy(lg2[N:2*N][None], torch.tensor([target]))), 4))
