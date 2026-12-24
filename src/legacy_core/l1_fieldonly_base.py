# -*- coding: utf-8 -*-
"""l1_fieldonly_base.py: train the 6.8M L1 FieldSlotFastL1 base on 94 QA only
(no dictionary/prose); save bare base; later freeze for field-only course arms.
1 seed; diagnostic; NOT Gate2c/T2/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from gate2c_v4_eval import FieldSlotFastL1, build_slots, stack_slots, toks

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "l1_bare_base_weights.pt")


def main():
    torch.manual_seed(20261311)
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = man["kb"]; sid = {x["id"]: i for i, x in enumerate(kb)}
    slots = build_slots(kb); sids, smask = stack_slots(slots)
    train = man["train_queries"]
    tr_x = [toks(x["prompt"]) for x in train]; tr_y = torch.tensor([sid[x["slot"]] for x in train], dtype=torch.long)
    m = FieldSlotFastL1(); m._slot_ids = sids; m._slot_mask = smask
    opt = torch.optim.Adam(m.parameters(), lr=5e-4); t0 = time.time(); steps = 2000
    for step in range(steps):
        idx = torch.randint(0, len(tr_x), (16,)); qs = [tr_x[int(i)] for i in idx]
        ml = max(len(q) for q in qs); pad = torch.zeros((len(qs), ml), dtype=torch.long)
        for j, q in enumerate(qs): pad[j, :len(q)] = torch.tensor(q, dtype=torch.long)
        logits = m(pad, None, use_pos_query=False)[:, -1, :42]
        loss = F.cross_entropy(logits, tr_y[idx]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0 or step == steps-1: print("BASE", step, round(float(loss.detach()), 4), flush=True)
    m.eval()
    torch.save({"state_dict": m.state_dict(), "params": sum(p.numel() for p in m.parameters()), "seed": 20261311,
                "note": "bare base on 94 QA only; no dictionary/prose; freeze for field-only course arms"},
               OUT)
    print("SAVED", OUT, "params", sum(p.numel() for p in m.parameters()), "elapsed", round(time.time()-t0, 1), flush=True)


if __name__ == "__main__":
    main()
