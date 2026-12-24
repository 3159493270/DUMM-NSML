# -*- coding: utf-8 -*-
"""native_r2p_eos_strong.py: R2p — continue R2h multimodal label training with stronger EOS
weight (20) + 20% old-text replay, to test whether open-vocab label exact becomes >0."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2g_multimodal_label as G

OUT = os.path.join(HERE, "native_r2p_eos_strong_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2p_eos", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r2h_mm", "seed20261221_trained.pt")
STEPS, CHUNK, SEED = 1000, 64, 20261221
EOS_W = 20.0


def old_text_chunks():
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    stream = []
    for c in cards:
        if c.get("split") != "train": continue
        stream += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    return [stream[i:i + CHUNK] for i in range(0, len(stream) - CHUNK, CHUNK)]


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE); label_items = G.load_items("train"); text_items = old_text_chunks()
    cw = torch.ones(N.V); cw[N.EOS] = EOS_W
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; losses = []; t0 = time.time(); m.train()
    print("label", len(label_items), "text", len(text_items), "base_active", int(m.dyn_active.sum()), flush=True)
    for step in range(1, STEPS + 1):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        if step % 5 == 0:
            chunk = text_items[(step // 5) % len(text_items)]
            logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long)); loss = F.cross_entropy(logits, target)
        else:
            chunk, plen, label, mod = label_items[(step - 1) % len(label_items)]
            logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
            mask = torch.zeros_like(target, dtype=torch.bool); mask[plen - 1:] = True
            loss = F.cross_entropy(logits[mask], target[mask], weight=cw)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 250 == 0: print(step, round(sum(losses[-250:]) / 250, 4), int(m.dyn_active.sum()), flush=True)
    m.eval(); mm = G.eval_mm(m); text = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "r2p_eos_strong"}, NEW_CKPT)
    res = {"note": "R2p stronger EOS weight20 + 20% replay on R2h checkpoint; open-vocab label exact; no comments posted",
           "base_checkpoint": BASE, "checkpoint": NEW_CKPT, "steps": STEPS, "eos_weight": EOS_W,
           "loss_first": round(losses[0], 4), "loss_last250": round(sum(losses[-250:]) / 250, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "multimodal": mm, "text_dev_ce": text,
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
