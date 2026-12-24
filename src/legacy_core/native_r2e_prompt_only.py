# -*- coding: utf-8 -*-
"""native_r2e_prompt_only.py: R2e diagnostic — train ONLY prompt-window chunks (cat/sun first segment)
on same NativeFieldDyn to see if prompt->bit mapping can be learned at all; no windows/replay this round.
No comment writes."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T

OUT = os.path.join(HERE, "native_r2e_prompt_only_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2e_prompt_only", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r3_replay", "seed20261221_replay.pt")
CHUNK, STEPS, SEED = 64, 2000, 20261221


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE)
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8"))
    sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_chunk = cp + [int(x) for x in cb[:CHUNK - len(cp)]]
    s_chunk = sp + [int(x) for x in sb[:CHUNK - len(sp)]]
    items = [(c_chunk, len(cp))] * 1 + [(s_chunk, len(sp))] * 1
    print("base_active", int(m.dyn_active.sum()), "cat_prompt_len", len(cp), "sun_prompt_len", len(sp), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
    losses = []; t0 = time.time(); m.train()
    for step in range(1, STEPS + 1):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk, plen = items[(step - 1) % 2]
        logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
        mask = torch.zeros_like(target, dtype=torch.bool); mask[plen - 1:] = True
        loss = F.cross_entropy(logits[mask][:, :2], target[mask])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 500 == 0:
            print(f"step {step} loss {sum(losses[-500:])/500:.4f} active {int(m.dyn_active.sum())}", flush=True)
    m.eval()
    cat_pred = E.gen_bits(m, cp, 1024); sun_pred = E.gen_bits(m, sp, 1024)
    ck = CHUNK - len(cp); sk = CHUNK - len(sp)
    cat_full = E.bits_metrics(cat_pred, cb); sun_full = E.bits_metrics(sun_pred, sb)
    cat_first = E.bits_metrics(cat_pred[:ck], cb[:ck]); sun_first = E.bits_metrics(sun_pred[:sk], sb[:sk])
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "r2e_prompt_only"}, NEW_CKPT)
    res = {"note": "R2e prompt-only diagnostic: cat/sun first-segment prompt-window chunks only; same NativeFieldDyn; no windows/replay",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "steps": STEPS,
           "loss_first": round(losses[0], 4), "loss_last500": round(sum(losses[-500:]) / 500, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1),
           "cat_full": cat_full, "cat_first_segment": cat_first, "sun_full": sun_full, "sun_first_segment": sun_first,
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
