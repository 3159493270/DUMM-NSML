# -*- coding: utf-8 -*-
"""Diagnostic run of tutor lesson 001 on the v10 standalone L1 student.
NOT a formal exam, NOT the unified-field student, Q12 not answerable by this
visual student; exam items are rendered equivalents, not the ASCII sketches.
Not used for training."""
import json, os, sys, time
import numpy as np
import torch
from sklearn.datasets import load_digits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from atom_l1_unified_student import L1UnifiedStudent, resize_digits
from atom_l1_math_operators_v2 import render as op_render, SYMBOLS as OPS
from atom_l1_math_operators_v2 import FONTS_HOLD as OP_HO
from atom_l1_language_graphemes import render as lang_render
from atom_l1_graphic_primitives import render as graphic_render, CLASSES as GCLASSES
from atom_l1_unified_student import build_data

# The pre-registered data split is not recreated here just for labels; we read
# the v10 model and independently render the exam-like raw inputs.
from field_v14_train import load_pairs
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "相元_原子表_v2", "language_feed_v0"))
from build_phonology import parse_syllable


def main():
    t0 = time.time(); torch.set_num_threads(4)
    # labels/names matching build_data in atom_l1_unified_student
    pairs, _, _, _ = load_pairs()
    chars = [p["char"] for p in pairs]
    init_names = sorted(set(p["initial"] for p in pairs))
    finals = []; tones = []
    for p in pairs:
        parsed = parse_syllable(p["pinyin"]); finals.append(parsed[1]); tones.append(int(parsed[2]))
    fnames = sorted(set(finals)); tnames = sorted(set(tones))
    model = L1UnifiedStudent()
    model.load_state_dict(torch.load(os.path.join(HERE, "atom_l1_unified_student_v10_seed20262871.pt"), map_location="cpu"))
    model.eval()
    rows = []
    def ask(q, raw, head, ans):
        x = torch.tensor(raw, dtype=torch.float32)[None, None]
        with torch.no_grad():
            pred = int(model(x)[head].argmax(-1).item())
        rows.append({"q": q, "raw_kind": "rendered-equivalent diagnostic", "answer": ans, "pred": pred,
                     "correct": bool(pred == ans)})
    # Q1A: a real sklearn 4 (not the ASCII sketch); answer key = 4
    d = load_digits()
    idx4 = int(np.where(d.target == 4)[0][0])
    digit_pred_raw = resize_digits(d.data[idx4:idx4 + 1])[0]
    x = digit_pred_raw[None]
    with torch.no_grad():
        p = int(model(x)[0].argmax(-1).item())
    rows.append({"q": "1A", "raw_kind": "sklearn 8x8 digit 4 (diagnostic, not ASCII sketch)", "answer": 4, "pred": p, "correct": bool(p == 4)})
    # Q1B: '+' via holdout font, answer '+'
    rng = np.random.default_rng(20262901)
    with torch.no_grad():
        p = int(model(torch.tensor(op_render(OP_HO[0], "+", rng), dtype=torch.float32)[None, None])[1].argmax(-1).item())
    rows.append({"q": "1B", "raw_kind": "operator + in holdout font Consolas", "answer": OPS.index("+"), "pred": p, "correct": bool(p == OPS.index("+"))})
    # Q2-Q5: holdout font deng; answers from lesson key
    for q, ch, head, key, ans_text in [
        ("2", "日", 2, chars.index("日"), "日"),
        ("3", "人", 3, init_names.index("r"), "r"),
        ("4", "天", 4, fnames.index("ian"), "ian"),
        ("5", "水", 5, tnames.index(3), "3")]:
        z = torch.tensor(lang_render("deng.ttf", ch, rng), dtype=torch.float32)[None, None]
        with torch.no_grad():
            p = int(model(z)[head].argmax(-1).item())
        rows.append({"q": q, "raw_kind": "grapheme %s in holdout font deng" % ch, "answer": key, "pred": p, "correct": bool(p == key), "answer_text": ans_text})
    # Q6-Q11: graphic primitives exactly the answer-key classes, new seed
    for i, cls in enumerate(GCLASSES):
        q = str(6 + i)
        x = torch.tensor(graphic_render(cls, rng), dtype=torch.float32)[None, None]
        with torch.no_grad():
            p = int(model(x)[6].argmax(-1).item())
        rows.append({"q": q, "raw_kind": "new-seed synthetic %s (diagnostic, not ASCII sketch)" % cls,
                     "answer": GCLASSES.index(cls), "pred": p, "correct": bool(p == GCLASSES.index(cls)), "answer_text": cls})
    # Q12: not administered to the visual student
    rows.append({"q": "12A-D", "raw_kind": "textual judgment", "answer": None, "pred": None, "correct": None,
                 "note": "not answered by this visual student"})
    score = sum(1 for r in rows if r["correct"] is True)
    res = {"diagnostic": True, "formal_exam": False, "student": "atom_l1_unified_student_v10 seed 20262871",
           "student_is_unified_field_backbone": False, "student_passed_l1_preregistration": True,
           "exam": "atom_tutor_lesson_001.md", "max_administered": 12, "score": score,
           "q12": "not administered; max total exam was 16, this run only covers 12",
           "rows": rows, "elapsed_s": round(time.time() - t0, 1),
           "note": "Diagnostic only, not formal exam, not unified-field student, exam items are rendered equivalents; exam not used for training; no release."}
    open(os.path.join(HERE, "atom_tutor_exam_001_v10_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
