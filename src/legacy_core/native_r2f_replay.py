# -*- coding: utf-8 -*-
"""native_r2f_replay.py: after R2f segmented bit adapter, run old-text replay and re-test
cat/sun segment exams + text CE on same NativeFieldDyn. No comment writes."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2

OUT = os.path.join(HERE, "native_r2f_replay_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2f_replay", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r2f_segment", "seed20261221_trained.pt")
CHUNK, SEED = 64, 20261221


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
    cp2 = F2.gen_segments(m, cp, c_pos, c_lens)[:len(cb)]
    sp2 = F2.gen_segments(m, sp, s_pos, s_lens)[:len(sb)]
    return E.bits_metrics(cp2, cb), E.bits_metrics(sp2, sb)


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE)
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8"))
    sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    before_cat, before_sun = seg_eval(m, cp, sp, cb, sb, c_items, s_items)
    before_text = R2.text_ce(m, True, True)
    data = torch.tensor(text_stream(), dtype=torch.long)
    m.field_ids = torch.zeros(0, dtype=torch.long)
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; pos = 0; rl = []; t0 = time.time(); m.train()
    for step in range(1, 301):
        if pos + CHUNK > len(data): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        lg, tg = m.train_chunk(chunk); loss = F.cross_entropy(lg, tg)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        rl.append(float(loss.detach()))
    m.eval()
    after_cat, after_sun = seg_eval(m, cp, sp, cb, sb, c_items, s_items)
    after_text = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "r2f_segment+text_replay"}, NEW_CKPT)
    res = {"note": "R2f segmented bit adapter + old text replay 300 steps; same NativeFieldDyn; no comment writes",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "replay_steps": 300,
           "replay_loss_last100": round(sum(rl[-100:]) / 100, 4),
           "before": {"cat": before_cat, "sun": before_sun, "text_full": before_text},
           "after": {"cat": after_cat, "sun": after_sun, "text_full": after_text},
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
