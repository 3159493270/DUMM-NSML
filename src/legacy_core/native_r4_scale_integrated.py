# -*- coding: utf-8 -*-
"""native_r4_scale_integrated.py: R4 scale test — D256 ScaledFieldDyn on the integrated R0j recipe
(field recall 600 + text replay 80 + segmented bits 100), audit field/cat/sun/text.
No comments posted."""
import json, os, sys, random, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_r2_exams_controls as R2
import native_r2f_segment_pos as F2
import native_r4_scaled as R4
import native_r0c_field_backbone as C
import native_r0e_integration_audit as A

OUT = os.path.join(HERE, "native_r4_scale_integrated_results.json")
CKPT = os.path.join(HERE, "ckpt_r4_scale_integrated", "seed20261221_trained.pt")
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
    torch.manual_seed(SEED); random.seed(SEED)
    m = R4.ScaledFieldDyn(); params = sum(p.numel() for p in m.parameters())
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png")); sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_items = F2.build_task(cp, cb, 200); s_items = F2.build_task(sp, sb, 220); items = c_items + s_items
    m.train(); opt = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version; rng = random.Random(SEED)
    for step in range(1, 601):
        v = rng.choice(C.VALS); y = torch.tensor([C.VALS.index(v)])
        loss = F.cross_entropy(C.logits_full(m, v)[None], y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version
    text = torch.tensor(text_stream(), dtype=torch.long); m.field_ids = torch.zeros(0, dtype=torch.long); pos = 0
    opt = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version
    for step in range(1, 81):
        if pos + 64 > len(text): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        ch = text[pos:pos + 64]; pos += 64
        lg, tg = m.train_chunk(ch); lo = F.cross_entropy(lg, tg)
        opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version
    opt = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version
    for step in range(1, 101):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        ch, plen, posv = items[(step - 1) % len(items)]
        lg, tg = m.train_chunk(torch.tensor(ch, dtype=torch.long))
        mask = torch.zeros_like(tg, dtype=torch.bool); mask[plen - 1:] = True
        lo = F.cross_entropy(lg[mask][:, :2], tg[mask])
        opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=R4.LR); seen = m.param_version
    m.eval()
    with torch.no_grad():
        ffull = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        foff = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
    cat, sun = A.seg_eval(m, cp, sp, cb, sb, c_items, s_items)
    tce = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "D": R4.D}, CKPT)
    res = {"note": "R4 D256 integrated R0j recipe: field recall+replay+segmented bits; no comments posted",
           "checkpoint": CKPT, "D": R4.D, "params": params,
           "field_full": round(ffull, 4), "field_memoff": round(foff, 4),
           "cat": cat, "sun": sun, "text_dev_ce": tce, "active_neurons": int(m.dyn_active.sum()),
           "grow_events": m.grow_events, "prune_events": m.prune_events,
           "compare_D128_R0j_mean": {"field_full": .625, "cat": .7292, "sun": .7721, "text": 1.9521},
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
