# -*- coding: utf-8 -*-
"""native_r3_controls.py: R3 training-period controls — no-field / no-dynamic-neuron / both off
on the SAME R3 recipe (Bili/NetEase read-only + old text replay), from base cycle2; compare text CE.
No comments posted."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r3_replay as R3

OUT = os.path.join(HERE, "native_r3_controls_results.json")
CKPT_DIR = os.path.join(HERE, "ckpt_r3_controls")
BASE = T.BASE_CKPT
STEPS, CHUNK, SEED = 600, 64, 20261221


def run(mode, data):
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE)
    if mode in ("no_dyn", "both"):
        with torch.no_grad(): m.dyn_active.zero_()
        m._plastic_update = lambda err: None
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; pos = 0; losses = []; t0 = time.time(); m.train()
    for step in range(1, STEPS + 1):
        if pos + CHUNK > len(data):
            pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        if mode in ("no_field", "both"):
            m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        logits, target = m.train_chunk(chunk); loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
    m.eval()
    full = R2.text_ce(m, True, True); off = R2.text_ce(m, False, True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    ck = os.path.join(CKPT_DIR, "seed20261221_%s.pt" % mode)
    torch.save({"seed": SEED, "model": m.state_dict(), "mode": mode}, ck)
    return {"mode": mode, "checkpoint": ck, "loss_first": round(losses[0], 4),
            "loss_last100": round(sum(losses[-100:]) / 100, 4),
            "active_neurons": int(m.dyn_active.sum()), "text_full": full, "text_memoff": off,
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    new = R3.new_material_seqs(); rep = R3.replay_seqs()
    data = torch.tensor([t for s in new * 10 + rep for t in s], dtype=torch.long)
    res = {"note": "R3 training-period controls: no-field/no-dyn/both off on same recipe; same car; no comments posted",
           "base_checkpoint": BASE, "new_seqs": len(new), "replay_seqs": len(rep), "steps": STEPS, "runs": {}}
    for mode in ("no_field", "no_dyn", "both"):
        r = run(mode, data); res["runs"][mode] = r
        print(mode, {k: r[k] for k in ("loss_last100", "active_neurons", "text_full", "text_memoff")}, flush=True)
    res["reference_full_r3"] = {"text_full": 1.9331, "text_memoff": 1.9325, "active_neurons": 205}
    res["read_only"] = True; res["comments_posted"] = 0
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
