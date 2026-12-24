# -*- coding: utf-8 -*-
"""native_r0t_training_controls.py: G3 training-period controls on exam recipe from r200:
no_dyn / no_field / both (1 seed) — field recall, segmented cat/sun, text. No comments posted."""
import json, os, sys, random, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2f_segment_pos as F2
import native_r2_exams_controls as R2
import native_r0c_field_backbone as C
import native_r0e_integration_audit as A

OUT = os.path.join(HERE, "native_r0t_training_controls_results.json")
BASE = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")
SEED = 20261221


def text_stream():
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    s = []
    for c in cards:
        if c.get("split") != "train": continue
        s += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    return s


def main():
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220); items = c_items + s_items
    text = torch.tensor(text_stream(), dtype=torch.long)
    res = {"note": "R0t training-period exam controls from r200 (no_dyn/no_field/both; 1 seed); no comments posted", "runs": {}}
    for mode in ("no_dyn", "no_field", "both"):
        torch.manual_seed(SEED); random.seed(SEED); t0 = time.time()
        m, _ = T.load_dyn(BASE); m.train()
        if mode in ("no_dyn", "both"):
            with torch.no_grad(): m.dyn_active.zero_()
            m._plastic_update = lambda err: None
        opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        # field recall phase only if field is allowed
        if mode == "no_dyn":
            rng = random.Random(SEED)
            for step in range(1, 601):
                v = rng.choice(C.VALS); y = torch.tensor([C.VALS.index(v)])
                loss = F.cross_entropy(C.logits_full(m, v)[None], y)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        # replay 80
        pos = 0
        for step in range(1, 81):
            if mode in ("no_field", "both"):
                if pos + 64 > len(text): pos = 0
                m.field_ids = torch.zeros(0, dtype=torch.long)
            elif pos + 64 > len(text):
                pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
            ch = text[pos:pos + 64]; pos += 64
            if mode in ("no_field", "both"): m.field_ids = torch.zeros(0, dtype=torch.long)
            lg, tg = m.train_chunk(ch); lo = F.cross_entropy(lg, tg)
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        # bit 100
        for step in range(1, 101):
            m.field_ids = torch.zeros(0, dtype=torch.long)
            ch, plen, posv = items[(step - 1) % len(items)]
            lg, tg = m.train_chunk(torch.tensor(ch, dtype=torch.long))
            mask = torch.zeros_like(tg, dtype=torch.bool); mask[plen - 1:] = True
            lo = F.cross_entropy(lg[mask][:, :2], tg[mask])
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        m.eval()
        with torch.no_grad():
            ff = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
            fo = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        cat, sun = A.seg_eval(m, cp, sp, cb, sb, c_items, s_items)
        res["runs"][mode] = {"field_full": round(ff, 4), "field_memoff": round(fo, 4), "cat": cat, "sun": sun,
                             "text_full": R2.text_ce(m, True, True), "active_neurons": int(m.dyn_active.sum()),
                             "elapsed_s": round(time.time() - t0, 1)}
        print(mode, res["runs"][mode], flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
