# -*- coding: utf-8 -*-
"""native_r0new_smoke.py: smoke test for R0-new addressable field reader.
128 random key->value pairs written into field_ids; query one key; fresh random mapping
each episode (weights cannot memorize the mapping); full slot reader vs no-slot (memoff).
No comment writes."""
import json, os, sys, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
from native_field_addressable import FieldDynAddressable

OUT = os.path.join(HERE, "native_r0new_smoke_results.json")
CKPT = os.path.join(HERE, "ckpt_r0new_addressable", "smoke_seed20261221.pt")
N_PAIRS = 128
STEPS = 1500
BATCHQ = 8
SEED = 20261221


def make_episode(gen):
    keys = torch.arange(N_PAIRS, dtype=torch.long)
    vals = torch.randperm(N_PAIRS, generator=gen) + N_PAIRS
    field = torch.stack([keys, vals], dim=1).reshape(-1)
    qi = int(torch.randint(0, N_PAIRS, (1,), generator=gen).item())
    return field, keys[qi], int(vals[qi])


def eval_episodes(m, n, gen, use_slots=True):
    ex = 0; samples = []
    with torch.no_grad():
        for _ in range(n):
            field, q, target = make_episode(gen)
            m.field_ids = field
            lg = m._op_slots(q[None], mem_on=True, use_slots=use_slots)[-1]
            pred = int(torch.argmax(lg[N_PAIRS:2 * N_PAIRS]).item()) + N_PAIRS
            if pred == target: ex += 1
            if len(samples) < 5:
                samples.append({"key": int(q), "target": int(target), "pred": pred})
    return round(ex / max(1, n), 4), samples


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    gen = torch.Generator().manual_seed(SEED + 1)
    m = FieldDynAddressable(); m.train()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []
    for step in range(1, STEPS + 1):
        # one fresh mapping per step; train on 8 random query keys in this field
        keys = torch.arange(N_PAIRS, dtype=torch.long)
        vals = torch.randperm(N_PAIRS, generator=gen) + N_PAIRS
        field = torch.stack([keys, vals], dim=1).reshape(-1)
        qis = torch.randint(0, N_PAIRS, (BATCHQ,), generator=gen)
        m.field_ids = field
        ls = []
        for qi in qis:
            lg = m._op_slots(keys[int(qi)][None], mem_on=True, use_slots=True)[-1]
            target = vals[int(qi)] - N_PAIRS
            ls.append(F.cross_entropy(lg[N_PAIRS:2 * N_PAIRS][None], target[None]))
        loss = torch.stack(ls).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
        if step % 250 == 0:
            print(step, "loss", round(sum(losses[-250:]) / 250, 4), flush=True)
    m.eval()
    gen_eval = torch.Generator().manual_seed(SEED + 2)
    full, samples_full = eval_episodes(m, 200, gen_eval, True)
    gen_off = torch.Generator().manual_seed(SEED + 3)
    off, samples_off = eval_episodes(m, 200, gen_off, False)
    # persistence check: save/reload then read same fresh mapping
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "note": "r0new addressable field smoke"}, CKPT)
    m2 = FieldDynAddressable()
    st = torch.load(CKPT, map_location="cpu", weights_only=False)["model"]
    with torch.no_grad():
        m2.field_ids = torch.zeros_like(st["field_ids"])
    m2.load_state_dict(st, strict=True)
    m2.eval()
    gen2 = torch.Generator().manual_seed(SEED + 4)
    reloaded, _ = eval_episodes(m2, 100, gen2, True)
    res = {"note": "R0-new smoke: 128 random key->value slots in field; fresh random mapping per episode; addressable full-field slot reader vs no-slot; no comments posted",
           "pairs": N_PAIRS, "steps": STEPS, "full_acc": full, "no_slot_acc": off,
           "reloaded_full_acc": reloaded, "chance": round(1 / N_PAIRS, 4),
           "loss_first": round(losses[0], 4), "loss_last100": round(sum(losses[-100:]) / 100, 4),
           "params": sum(p.numel() for p in m.parameters()),
           "samples_full": samples_full, "samples_no_slot": samples_off,
           "checkpoint": CKPT, "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
