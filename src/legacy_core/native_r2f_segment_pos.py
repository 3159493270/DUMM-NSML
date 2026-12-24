# -*- coding: utf-8 -*-
"""native_r2f_segment_pos.py: R2f exam-adapter diagnostic — segment-index token + prompt
for all 1,024 bits (chunked readout), same NativeFieldDyn; test full bit reconstruction.
No comment writes. This is a segmented exam interface, not single-prompt end-to-end."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r2f_segment_pos_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2f_segment", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r3_replay", "seed20261221_replay.pt")
CHUNK, STEPS, SEED = 64, 2000, 20261221


def build_task(prompt, bits, pos_base):
    avail = CHUNK - len(prompt) - 1  # one position token
    items = []
    for k, start in enumerate(range(0, len(bits), avail)):
        seg = [int(x) for x in bits[start:start + avail]]
        pos = pos_base + k
        chunk = prompt + [pos] + seg
        items.append((chunk, len(prompt) + 1, pos))
    return items


def gen_segments(m, prompt, pos_list, lens):
    out = []
    for pos, n in zip(pos_list, lens):
        m.field_ids = torch.tensor(prompt + [pos], dtype=torch.long)
        with torch.no_grad():
            for _ in range(n):
                lg = m._op(m._ctx())[-1]
                nxt = int(torch.argmax(lg[[0, 1]]).item()); out.append(nxt)
                m.field_ids = torch.cat([m.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
    return out


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE)
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8"))
    sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = build_task(cp, cb, 200); s_items = build_task(sp, sb, 220)
    items = c_items + s_items
    c_pos = [x[2] for x in c_items]; c_lens = [len(x[0]) - x[1] for x in c_items]
    s_pos = [x[2] for x in s_items]; s_lens = [len(x[0]) - x[1] for x in s_items]
    print("items", len(items), "cat_segs", len(c_items), "sun_segs", len(s_items),
          "cat_lens", c_lens, "sun_lens", s_lens, "base_active", int(m.dyn_active.sum()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
    losses = []; t0 = time.time(); m.train()
    for step in range(1, STEPS + 1):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk, plen, pos = items[(step - 1) % len(items)]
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
    c_pred = gen_segments(m, cp, c_pos, c_lens)[:len(cb)]
    s_pred = gen_segments(m, sp, s_pos, s_lens)[:len(sb)]
    cat = E.bits_metrics(c_pred, cb); sun = E.bits_metrics(s_pred, sb)
    cat["baseline_majority_zero_acc"] = round(float((cb == 0).mean()), 4)
    sun["baseline_majority_zero_acc"] = round(float((sb == 0).mean()), 4)
    text_ce = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "r2f_segment_pos"}, NEW_CKPT)
    res = {"note": "R2f segmented exam adapter: prompt + segment-index token -> segment bits; all 1024 bits; same NativeFieldDyn; not single-prompt end-to-end",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "steps": STEPS,
           "loss_first": round(losses[0], 4), "loss_last500": round(sum(losses[-500:]) / 500, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "cat": cat, "feeling_sun": sun, "text_dev_ce": text_ce,
           "cat_segments": len(c_items), "sun_segments": len(s_items),
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
