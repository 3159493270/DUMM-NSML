# -*- coding: utf-8 -*-
"""native_r2h_multimodal_fix.py: R2h — multimodal label training with EOS-strong supervision +
interleaved old-text replay (same NativeFieldDyn); re-test label exact + text CE. No comment writes."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2g_multimodal_label as G

OUT = os.path.join(HERE, "native_r2h_multimodal_fix_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2h_mm", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r2f_replay", "seed20261221_trained.pt")
CHUNK, STEPS, SEED = 64, 1500, 20261221
EOS_W = 5.0


def old_text_chunks():
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    stream = []
    for c in cards:
        if c.get("split") != "train": continue
        stream += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    out = []
    for i in range(0, len(stream) - CHUNK, CHUNK):
        out.append(stream[i:i + CHUNK])
    return out


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE)
    label_items = G.load_items("train")
    text_items = old_text_chunks()
    print("label_items", len(label_items), "text_chunks", len(text_items), "base_active", int(m.dyn_active.sum()), flush=True)
    # class weights: only EOS boosted
    cw = torch.ones(N.V); cw[N.EOS] = EOS_W
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
    losses = []; t0 = time.time(); m.train()
    lbl_steps = 0; txt_steps = 0
    for step in range(1, STEPS + 1):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        use_text = (step % 5 == 0)  # 20% replay
        if use_text:
            chunk = text_items[(step // 5) % len(text_items)]
            logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
            loss = F.cross_entropy(logits, target); txt_steps += 1
        else:
            chunk, plen, label, mod = label_items[(step - 1) % len(label_items)]
            logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
            mask = torch.zeros_like(target, dtype=torch.bool); mask[plen - 1:] = True
            loss = F.cross_entropy(logits[mask], target[mask], weight=cw[:logits.shape[-1]]); lbl_steps += 1
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 300 == 0:
            print(f"step {step} loss {sum(losses[-300:])/300:.4f} active {int(m.dyn_active.sum())}", flush=True)
    m.eval()
    mm = G.eval_mm(m)
    text_ce = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "r2h_mm_eos_replay"}, NEW_CKPT)
    res = {"note": "R2h multimodal label: EOS weight 5 + 20% old-text replay; same NativeFieldDyn; no comments posted",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "steps": STEPS,
           "label_steps": lbl_steps, "text_steps": txt_steps, "eos_weight": EOS_W,
           "loss_first": round(losses[0], 4), "loss_last300": round(sum(losses[-300:]) / 300, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "multimodal": mm, "text_dev_ce": text_ce,
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
