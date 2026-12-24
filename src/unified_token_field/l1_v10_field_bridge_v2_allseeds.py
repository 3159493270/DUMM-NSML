# -*- coding: utf-8 -*-
"""Bridge v2 diagnostic across all v10 seeds: actual atom-table indexes in one
UnifiedTokenField; standalone student; not end-to-end; no release."""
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
SEEDS = [20262871, 20262872, 20262873]


def load_atoms():
    atoms = []
    for f in FILES:
        for line in open(os.path.join(ATOM_DIR, f), encoding="utf-8"):
            if line.strip(): atoms.append(json.loads(line))
    return atoms


def main():
    t0 = time.time(); torch.set_num_threads(4)
    atoms = load_atoms(); ids = [a["id"] for a in atoms]; idx = {v: i for i, v in enumerate(ids)}
    pairs, _, _, _ = load_pairs(); chars = [p["char"] for p in pairs]
    init_names = sorted(set(p["initial"] for p in pairs))
    finals = []; tones = []
    for p in pairs:
        parsed = parse_syllable(p["pinyin"]); finals.append(parsed[1]); tones.append(int(parsed[2]))
    fnames = sorted(set(finals)); tnames = sorted(set(tones))
    d = load_digits(); idx4 = int(np.where(d.target == 4)[0][0]); x_digit = resize_digits(d.data[idx4:idx4 + 1])
    rng = np.random.default_rng(20262911)
    x_op = torch.tensor(op_render(OP_HO[0], "+", rng), dtype=torch.float32)[None, None]
    x_zh = torch.tensor(lang_render("deng.ttf", "日", rng), dtype=torch.float32)[None, None]
    gx = [torch.tensor(graphic_render(gc, rng), dtype=torch.float32)[None, None] for gc in GCLASSES]
    allres = []
    for seed in SEEDS:
        model = L1UnifiedStudent()
        model.load_state_dict(torch.load(os.path.join(HERE, "atom_l1_unified_student_v10_seed%d.pt" % seed), map_location="cpu"))
        model.eval(); field = UnifiedTokenField(); rows = []
        def add(atom_id, answer, pred, raw_kind):
            field.append("xiangyuan", "l1.atom", idx[atom_id])
            rows.append({"atom_id": atom_id, "atom_index": idx[atom_id], "answer": answer, "pred": pred,
                         "correct": bool(answer == pred), "raw_kind": raw_kind})
        with torch.no_grad(): p = int(model(x_digit)[0].argmax(-1).item())
        add("math.symbol.%d" % p, 4, p, "digit 4")
        with torch.no_grad(): p = int(model(x_op)[1].argmax(-1).item())
        add("math.operator.%02d" % p, OPS.index("+"), p, "operator +")
        with torch.no_grad(): z = model(x_zh)
        pg, pi, pf, pt = [int(z[h].argmax(-1).item()) for h in (2, 3, 4, 5)]
        add("lang.grapheme.%x" % ord(chars[pg]), chars.index("日"), pg, "grapheme 日")
        add("lang.phoneme.initial.%s" % init_names[pi], init_names.index("r"), pi, "initial 日")
        add("lang.phoneme.final.%s" % fnames[pf], fnames.index("i"), pf, "final 日")
        add("lang.phoneme.tone.%d" % tnames[pt], tnames.index(4), pt, "tone 日")
        for i, gc in enumerate(GCLASSES):
            with torch.no_grad(): p = int(model(gx[i])[6].argmax(-1).item())
            add("graphic.primitive.%s" % GCLASSES[p], i, p, "graphic " + gc)
        field.assert_unified(); path = os.path.join(HERE, "l1_v10_field_bridge_v2_seed%d_field.json" % seed); field.save(path)
        loaded = UnifiedTokenField.load(path)
        allres.append({"seed": seed, "n_tokens": len(field.tokens), "score": sum(1 for r in rows if r["correct"]),
                       "wrong": [r for r in rows if not r["correct"]], "reload_exact": len(loaded.tokens) == len(field.tokens)})
        print("SEED", seed, "score", allres[-1]["score"], "wrong", [r["atom_id"] for r in allres[-1]["wrong"]], flush=True)
    res = {"bridge": "v10 all seeds -> actual atom indexes in one UnifiedTokenField",
           "student_is_unified_field_backbone": False, "atom_table_total": len(atoms), "seeds": allres,
           "note": "diagnostic bridge only; standalone student; not end-to-end; not L1 full; no release",
           "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "l1_v10_field_bridge_v2_allseeds_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
