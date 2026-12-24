# -*- coding: utf-8 -*-
"""Bridge: run the passing L1 unified student v8 on raw items, map its atom
predictions into ONE UnifiedTokenField (xiangyuan tokens), save/reload.
Prototype only: the student is a standalone CNN, NOT the unified-field
backbone; the bridge is not end-to-end learning; no release."""
import json, os, sys, time
import numpy as np
import torch
from sklearn.datasets import load_digits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField
from atom_l1_unified_student import L1UnifiedStudent, resize_digits
from atom_l1_math_operators_v2 import render as op_render, SYMBOLS as OPS, FONTS_HOLD as OP_HO
from atom_l1_language_graphemes import render as lang_render
from atom_l1_graphic_primitives import render as graphic_render, CLASSES as GCLASSES
from field_v14_train import load_pairs
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "相元_原子表_v2", "language_feed_v0"))
from build_phonology import parse_syllable


def main():
    t0 = time.time(); torch.set_num_threads(4)
    pairs, _, _, _ = load_pairs()
    chars = [p["char"] for p in pairs]
    init_names = sorted(set(p["initial"] for p in pairs))
    finals = []; tones = []
    for p in pairs:
        parsed = parse_syllable(p["pinyin"]); finals.append(parsed[1]); tones.append(int(parsed[2]))
    fnames = sorted(set(finals)); tnames = sorted(set(tones))
    model = L1UnifiedStudent()
    model.load_state_dict(torch.load(os.path.join(HERE, "atom_l1_unified_student_v8_seed20262871.pt"), map_location="cpu"))
    model.eval()
    field = UnifiedTokenField()
    rows = []

    def add(kind, code, answer, pred, raw_kind):
        field.append("xiangyuan", kind, int(code))
        rows.append({"kind": kind, "code": int(code), "answer": answer, "pred": pred,
                     "correct": bool(answer == pred), "raw_kind": raw_kind})

    # digit 4
    d = load_digits(); idx4 = int(np.where(d.target == 4)[0][0])
    x = resize_digits(d.data[idx4:idx4 + 1])
    with torch.no_grad(): p = int(model(x)[0].argmax(-1).item())
    add("l1.digit", p, 4, p, "sklearn 8x8 digit 4")
    # operator +
    rng = np.random.default_rng(20262911)
    x = torch.tensor(op_render(OP_HO[0], "+", rng), dtype=torch.float32)[None, None]
    with torch.no_grad(): p = int(model(x)[1].argmax(-1).item())
    add("l1.operator", 10 + p, OPS.index("+"), p, "operator + holdout font")
    # one language glyph: 日 (grapheme/initial/final/tone)
    ch = "日"; ci = chars.index(ch)
    x = torch.tensor(lang_render("deng.ttf", ch, rng), dtype=torch.float32)[None, None]
    with torch.no_grad(): z = model(x)
    pg, pi, pf, pt = [int(z[h].argmax(-1).item()) for h in (2, 3, 4, 5)]
    add("l1.grapheme", 15 + pg, ci, pg, "grapheme 日 holdout font")
    add("l1.initial", 35 + pi, init_names.index("r"), pi, "initial of 日")
    add("l1.final", 49 + pf, fnames.index("ian"), pf, "final of 日")
    add("l1.tone", 61 + pt, tnames.index(3), pt, "tone of 日")
    # all 6 graphic primitives
    for gc in GCLASSES:
        x = torch.tensor(graphic_render(gc, rng), dtype=torch.float32)[None, None]
        with torch.no_grad(): p = int(model(x)[6].argmax(-1).item())
        add("l1.graphic", 66 + p, GCLASSES.index(gc), p, "synthetic graphic %s" % gc)
    field.assert_unified()
    field_path = os.path.join(HERE, "l1_v8_field_bridge_field.json")
    field.save(field_path)
    loaded = UnifiedTokenField.load(field_path); loaded.assert_unified()
    res = {"bridge": "v8 L1 student outputs -> one UnifiedTokenField (xiangyuan codes)",
           "student": "atom_l1_unified_student_v8 seed 20262871",
           "student_is_unified_field_backbone": False,
           "field": "one flat field; modality xiangyuan; codes 0..71; no page table; no captions",
           "n_tokens": len(field.tokens), "reload_exact": bool(len(loaded.tokens) == len(field.tokens)),
           "rows": rows, "wrong": [r for r in rows if not r["correct"]],
           "scope": "prototype bridge only: standalone L1 student mapping; not end-to-end; not L1 full; no learned field encoder",
           "elapsed_s": round(time.time() - t0, 1),
           "note": "one flat UnifiedTokenField with L1 atom tokens; no release."}
    open(os.path.join(HERE, "l1_v8_field_bridge_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
