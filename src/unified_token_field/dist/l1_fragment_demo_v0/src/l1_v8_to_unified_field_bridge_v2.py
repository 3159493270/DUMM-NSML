# -*- coding: utf-8 -*-
"""Bridge v2: v8 L1 student outputs mapped to ACTUAL atom-table indexes in
the one UnifiedTokenField (same order as atom_field_v5_candidates.py).
Not end-to-end; student is standalone; not full L1; no release."""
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

ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")
FILES = ["math_atoms.jsonl", "math_atoms_ext.jsonl", "math_atoms_ext2.jsonl",
         "language_atoms.jsonl", "multimodal_atoms.jsonl",
         "language_feed_v0/language_phonology_atoms.jsonl"]


def load_atoms():
    atoms = []
    for f in FILES:
        for line in open(os.path.join(ATOM_DIR, f), encoding="utf-8"):
            if line.strip(): atoms.append(json.loads(line))
    return atoms


def main():
    t0 = time.time(); torch.set_num_threads(4)
    atoms = load_atoms(); ids = [a["id"] for a in atoms]; idx = {v: i for i, v in enumerate(ids)}
    assert len(ids) == len(idx) == 235, len(ids)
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
    field = UnifiedTokenField(); rows = []

    def add(atom_id, answer, pred, raw_kind):
        field.append("xiangyuan", "l1.atom", idx[atom_id])
        rows.append({"atom_id": atom_id, "atom_index": idx[atom_id], "answer": answer, "pred": pred,
                     "correct": bool(answer == pred), "raw_kind": raw_kind})

    # digit 4
    d = load_digits(); idx4 = int(np.where(d.target == 4)[0][0])
    x = resize_digits(d.data[idx4:idx4 + 1])
    with torch.no_grad(): p = int(model(x)[0].argmax(-1).item())
    add("math.symbol.%d" % p, 4, p, "sklearn 8x8 digit 4")
    # operator +
    rng = np.random.default_rng(20262911)
    x = torch.tensor(op_render(OP_HO[0], "+", rng), dtype=torch.float32)[None, None]
    with torch.no_grad(): p = int(model(x)[1].argmax(-1).item())
    add("math.operator.%02d" % p, OPS.index("+"), p, "operator + holdout font")
    # language 日
    ch = "日"; ci = chars.index(ch); cp = ord(ch)
    x = torch.tensor(lang_render("deng.ttf", ch, rng), dtype=torch.float32)[None, None]
    with torch.no_grad(): z = model(x)
    pg, pi, pf, pt = [int(z[h].argmax(-1).item()) for h in (2, 3, 4, 5)]
    add("lang.grapheme.%x" % ord(chars[pg]), ci, pg, "grapheme 日 holdout font")
    add("lang.phoneme.initial.%s" % init_names[pi], init_names.index("r"), pi, "initial of 日")
    add("lang.phoneme.final.%s" % fnames[pf], fnames.index("i"), pf, "final of 日")
    add("lang.phoneme.tone.%d" % tnames[pt], tnames.index(4), pt, "tone of 日")
    # 6 graphic primitives
    for gc in GCLASSES:
        x = torch.tensor(graphic_render(gc, rng), dtype=torch.float32)[None, None]
        with torch.no_grad(): p = int(model(x)[6].argmax(-1).item())
        add("graphic.primitive.%s" % GCLASSES[p], GCLASSES.index(gc), p, "synthetic graphic %s" % gc)
    field.assert_unified()
    path = os.path.join(HERE, "l1_v8_field_bridge_v2_field.json"); field.save(path)
    loaded = UnifiedTokenField.load(path); loaded.assert_unified()
    res = {"bridge": "v8 L1 student predictions -> actual atom-table indexes in ONE UnifiedTokenField",
           "student": "atom_l1_unified_student_v8 seed 20262871",
           "student_is_unified_field_backbone": False,
           "atom_table_order": FILES, "atom_table_total": len(atoms),
           "n_tokens": len(field.tokens), "reload_exact": bool(len(loaded.tokens) == len(field.tokens)),
           "all_codes_are_actual_atom_indexes": all(r["atom_index"] < len(atoms) for r in rows),
           "rows": rows, "wrong": [r for r in rows if not r["correct"]],
           "scope": "prototype bridge only; actual atom-table indexes; standalone student; not end-to-end; not L1 full",
           "elapsed_s": round(time.time() - t0, 1),
           "note": "one flat UnifiedTokenField with actual atom indexes; no release."}
    open(os.path.join(HERE, "l1_v8_field_bridge_v2_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
