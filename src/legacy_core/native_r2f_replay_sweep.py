# -*- coding: utf-8 -*-
"""native_r2f_replay_sweep.py: sweep old-text replay lengths after R2f segmented checkpoint,
to find a cat/sun-bit + text-CE tradeoff (same NativeFieldDyn; no comments posted)."""
import json, os, sys, random, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2

OUT = os.path.join(HERE, "native_r2f_replay_sweep_results.json")
BASE = os.path.join(HERE, "ckpt_r2f_segment", "seed20261221_trained.pt")
CKPT_DIR = os.path.join(HERE, "ckpt_r2f_replay_sweep")
SEED = 20261221; CHUNK = 64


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
    data = torch.tensor(text_stream(), dtype=torch.long)
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220)
    res = {"note": "R2f replay-length sweep; segmented cat/sun + text CE; same car; no comment writes",
           "base_checkpoint": BASE, "runs": []}
    for n in (80, 120, 160, 200):
        torch.manual_seed(SEED); random.seed(SEED)
        m, _ = T.load_dyn(BASE)
        m.field_ids = torch.zeros(0, dtype=torch.long)
        opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; pos = 0; rl = []; m.train()
        for step in range(1, n + 1):
            if pos + CHUNK > len(data): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
            chunk = data[pos:pos + CHUNK]; pos += CHUNK
            lg, tg = m.train_chunk(chunk); loss = F.cross_entropy(lg, tg)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if m.param_version != seen:
                opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
            rl.append(float(loss.detach()))
        m.eval()
        c, s = seg_eval(m, cp, sp, cb, sb, c_items, s_items)
        tce = R2.text_ce(m, True, True)
        r = {"replay_steps": n, "cat": c, "sun": s, "text_full": tce, "replay_loss_last50": round(sum(rl[-50:]) / 50, 4),
             "active_neurons": int(m.dyn_active.sum())}
        res["runs"].append(r)
        os.makedirs(CKPT_DIR, exist_ok=True)
        torch.save({"seed": SEED, "model": m.state_dict(), "replay_steps": n}, os.path.join(CKPT_DIR, "seed20261221_r%d.pt" % n))
        print(n, "cat", c["bit_acc"], c["iou"], "sun", s["bit_acc"], s["iou"], "text", tce, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
