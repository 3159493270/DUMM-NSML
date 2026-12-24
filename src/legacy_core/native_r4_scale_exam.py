# -*- coding: utf-8 -*-
"""native_r4_scale_exam.py: R4 scale test on the exam task — D256 ScaledFieldDyn trained on
R2f segmented prompt/position bits (2000 steps) + 200-step old-text replay; same protocol.
No comment writes."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2
import native_r4_scaled as R4

OUT = os.path.join(HERE, "native_r4_scale_exam_results.json")
CKPT = os.path.join(HERE, "ckpt_r4_scale_exam", "seed20261221_trained.pt")
SEED = 20261221; CHUNK = 64; EXAM_STEPS = 2000; REPLAY_STEPS = 200


def text_stream():
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    s = []
    for c in cards:
        if c.get("split") != "train": continue
        s += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    return s


def seg_eval(m, cp, sp, cb, sb, c_items, s_items):
    c_pos = [x[2] for x in c_items]; c_lens = [len(x[0]) - x[1] for x in c_items]
    s_pos = [x[2] for x in s_items]; s_lens = [len(x[0]) - x[1] for x in s_items]
    cpred = F2.gen_segments(m, cp, c_pos, c_lens)[:len(cb)]
    spred = F2.gen_segments(m, sp, s_pos, s_lens)[:len(sb)]
    return E.bits_metrics(cpred, cb), E.bits_metrics(spred, sb)


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m = R4.ScaledFieldDyn(); params = sum(p.numel() for p in m.parameters())
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    items = c_items + s_items
    print("D", R4.D, "params", params, "items", len(items), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version; losses = []; t0 = time.time(); m.train()
    for step in range(1, EXAM_STEPS + 1):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk, plen, pos = items[(step - 1) % len(items)]
        logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
        mask = torch.zeros_like(target, dtype=torch.bool); mask[plen - 1:] = True
        loss = F.cross_entropy(logits[mask][:, :2], target[mask])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 500 == 0:
            print(f"exam step {step} loss {sum(losses[-500:])/500:.4f} active {int(m.dyn_active.sum())}", flush=True)
    # text replay 200 steps
    stream = torch.tensor(text_stream(), dtype=torch.long); m.field_ids = torch.zeros(0, dtype=torch.long)
    opt2 = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version; pos = 0; rl = []; m.train()
    for step in range(1, REPLAY_STEPS + 1):
        if pos + CHUNK > len(stream): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = stream[pos:pos + CHUNK]; pos += CHUNK
        lg, tg = m.train_chunk(chunk); loss = F.cross_entropy(lg, tg)
        opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt2.step()
        if m.param_version != seen:
            opt2 = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version
        rl.append(float(loss.detach()))
    m.eval()
    cat, sun = seg_eval(m, cp, sp, cb, sb, c_items, s_items)
    text = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "D": R4.D}, CKPT)
    res = {"note": "R4 scaled D256 exam test: R2f segmented bits + 200 replay; same protocol; no comment writes",
           "checkpoint": CKPT, "D": R4.D, "params": params, "exam_steps": EXAM_STEPS, "replay_steps": REPLAY_STEPS,
           "exam_loss_last500": round(sum(losses[-500:]) / 500, 4), "replay_loss_last100": round(sum(rl[-100:]) / 100, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "cat": cat, "sun": sun, "text_dev_ce": text,
           "compare_D128_r200": {"cat": .5967, "iou": .4970, "sun": .7139, "sun_iou": .6849, "text": 2.0452},
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
