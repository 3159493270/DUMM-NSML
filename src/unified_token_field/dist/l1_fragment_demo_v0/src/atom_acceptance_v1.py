# -*- coding: utf-8 -*-
"""Atom learning acceptance baseline v1.
This is a manifest/acceptance audit, NOT a claim that atoms are learned.
It separates: table structure -> raw<->atom -> held-out recognition -> rule
composition -> field memory. Only L0 table structure is currently passed;
the others are explicitly reported as not passed.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ATOM_DIR = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")
U = HERE


def load_rows(fn):
    p = os.path.join(ATOM_DIR, fn)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    files = ["math_atoms.jsonl", "math_atoms_ext.jsonl", "math_atoms_ext2.jsonl",
             "language_atoms.jsonl", "multimodal_atoms.jsonl",
             "language_feed_v0/language_phonology_atoms.jsonl"]
    rows = []
    per_file = {}
    for fn in files:
        rs = load_rows(fn)
        per_file[fn] = {"count": len(rs),
                        "status": _count(rs, "status"),
                        "source_ref_nonempty": sum(1 for r in rs if r.get("source_ref"))}
        rows += rs
    ids = [r["id"] for r in rows]
    by_domain = _count(rows, "domain")
    by_status = _count(rows, "status")
    table_ok = (len(ids) == len(set(ids)) and
                all(r.get("atomic") is True and r.get("can_split_into") == [] for r in rows) and
                all(r.get("source_ref") for r in rows))
    coverage = json.load(open(os.path.join(ATOM_DIR, "coverage_math_v3.json"), encoding="utf-8"))
    domains = {d["domain"]: d["status"] for d in coverage.get("domains", [])}
    v19 = json.load(open(os.path.join(U, "field_v19_results.json"), encoding="utf-8"))
    v14 = json.load(open(os.path.join(U, "field_v14_results.json"), encoding="utf-8"))
    v151 = json.load(open(os.path.join(U, "field_v15_1_results.json"), encoding="utf-8"))
    v25 = json.load(open(os.path.join(U, "field_v25_results.json"), encoding="utf-8"))
    v5 = json.load(open(os.path.join(U, "atom_field_v5_candidates_results.json"), encoding="utf-8"))
    dg_path = os.path.join(U, "atom_l1_math_digits_results.json")
    dg = json.load(open(dg_path, encoding="utf-8")) if os.path.exists(dg_path) else {}
    op_path = os.path.join(U, "atom_l1_math_operators_results.json")
    op = json.load(open(op_path, encoding="utf-8")) if os.path.exists(op_path) else {}
    op2_path = os.path.join(U, "atom_l1_math_operators_v2_results.json")
    op2 = json.load(open(op2_path, encoding="utf-8")) if os.path.exists(op2_path) else {}
    lg_path = os.path.join(U, "atom_l1_language_graphemes_results.json")
    lg = json.load(open(lg_path, encoding="utf-8")) if os.path.exists(lg_path) else {}
    ph_path = os.path.join(U, "atom_l1_language_phonology_results.json")
    ph = json.load(open(ph_path, encoding="utf-8")) if os.path.exists(ph_path) else {}
    tn_path = os.path.join(U, "atom_l1_language_tone_results.json")
    tn = json.load(open(tn_path, encoding="utf-8")) if os.path.exists(tn_path) else {}
    fn_path = os.path.join(U, "atom_l1_language_final_results.json")
    fn = json.load(open(fn_path, encoding="utf-8")) if os.path.exists(fn_path) else {}
    nr_path = os.path.join(U, "atom_l1_native_reconstruction_results.json")
    nr = json.load(open(nr_path, encoding="utf-8")) if os.path.exists(nr_path) else {}
    ak_path = os.path.join(U, "atom_l1_native_audio_k256_results.json")
    ak = json.load(open(ak_path, encoding="utf-8")) if os.path.exists(ak_path) else {}
    dr_path = os.path.join(U, "atom_l1_math_digit_recon_results.json")
    dr = json.load(open(dr_path, encoding="utf-8")) if os.path.exists(dr_path) else {}
    or_path = os.path.join(U, "atom_l1_math_operator_recon_results.json")
    orr = json.load(open(or_path, encoding="utf-8")) if os.path.exists(or_path) else {}
    grr_path = os.path.join(U, "atom_l1_language_grapheme_recon_results.json")
    grr = json.load(open(grr_path, encoding="utf-8")) if os.path.exists(grr_path) else {}
    gpr_path = os.path.join(U, "atom_l1_graphic_primitive_recon_results.json")
    gpr = json.load(open(gpr_path, encoding="utf-8")) if os.path.exists(gpr_path) else {}
    gpr2_path = os.path.join(U, "atom_l1_graphic_primitive_recon_v2_results.json")
    gpr2 = json.load(open(gpr2_path, encoding="utf-8")) if os.path.exists(gpr2_path) else {}
    gp_path = os.path.join(U, "atom_l1_graphic_primitives_results.json")
    gp = json.load(open(gp_path, encoding="utf-8")) if os.path.exists(gp_path) else {}
    us_path = os.path.join(U, "atom_l1_unified_student_results.json")
    us = json.load(open(us_path, encoding="utf-8")) if os.path.exists(us_path) else {}
    us2_path = os.path.join(U, "atom_l1_unified_student_v2_results.json")
    us2 = json.load(open(us2_path, encoding="utf-8")) if os.path.exists(us2_path) else {}
    us3_path = os.path.join(U, "atom_l1_unified_student_v3_results.json")
    us3 = json.load(open(us3_path, encoding="utf-8")) if os.path.exists(us3_path) else {}
    us4_path = os.path.join(U, "atom_l1_unified_student_v4_results.json")
    us4 = json.load(open(us4_path, encoding="utf-8")) if os.path.exists(us4_path) else {}
    us5_path = os.path.join(U, "atom_l1_unified_student_v5_results.json")
    us5 = json.load(open(us5_path, encoding="utf-8")) if os.path.exists(us5_path) else {}
    us6_path = os.path.join(U, "atom_l1_unified_student_v6_results.json")
    us6 = json.load(open(us6_path, encoding="utf-8")) if os.path.exists(us6_path) else {}
    us7_path = os.path.join(U, "atom_l1_unified_student_v7_results.json")
    us7 = json.load(open(us7_path, encoding="utf-8")) if os.path.exists(us7_path) else {}
    us8_path = os.path.join(U, "atom_l1_unified_student_v8_results.json")
    us8 = json.load(open(us8_path, encoding="utf-8")) if os.path.exists(us8_path) else {}
    us9_path = os.path.join(U, "atom_l1_unified_student_v9_results.json")
    us9 = json.load(open(us9_path, encoding="utf-8")) if os.path.exists(us9_path) else {}
    us10_path = os.path.join(U, "atom_l1_unified_student_v10_results.json")
    us10 = json.load(open(us10_path, encoding="utf-8")) if os.path.exists(us10_path) else {}
    ex_path = os.path.join(U, "atom_tutor_exam_001_v6_results.json")
    ex = json.load(open(ex_path, encoding="utf-8")) if os.path.exists(ex_path) else {}
    ex8_path = os.path.join(U, "atom_tutor_exam_001_v8_results.json")
    ex8 = json.load(open(ex8_path, encoding="utf-8")) if os.path.exists(ex8_path) else {}
    ex9_path = os.path.join(U, "atom_tutor_exam_001_v9_results.json")
    ex9 = json.load(open(ex9_path, encoding="utf-8")) if os.path.exists(ex9_path) else {}
    ex10_path = os.path.join(U, "atom_tutor_exam_001_v10_results.json")
    ex10 = json.load(open(ex10_path, encoding="utf-8")) if os.path.exists(ex10_path) else {}
    v19_runs = v19.get("runs", [])
    best_math_hold = max([r.get("holdout_acc", 0) for r in v19_runs] or [0])
    res = {
        "schema": "atom-learning-acceptance-v1",
        "status": "acceptance baseline; NOT a claim of atom learning; goal remains active",
        "inventory": {"total_atoms": len(rows), "by_domain": by_domain,
                      "by_status": by_status, "files": per_file,
                      "unique_ids": len(set(ids))},
        "coverage_math_v3": {"domains": domains,
                             "total": len(domains),
                             "partial": sum(1 for s in domains.values() if s == "partial"),
                             "seed": sum(1 for s in domains.values() if s == "seed"),
                             "not_started": sum(1 for s in domains.values() if s == "not_started")},
        "acceptance_levels": {
            "L0_table_structure": {
                "passed": bool(table_ok),
                "what": "unique atom ids; atomic=true; can_split_into=[]; source_ref nonempty",
                "caveat": "does not mean source verified or atom learned; ext/ext2 are needs_review"
            },
            "L1_raw_to_atom_and_back": {
                "passed": False,
                "what": "raw input (raw Unicode/math glyph/native patch/audio) -> atom token -> raw reconstruction",
                "evidence": "no learned raw->atom recognizer; native uses fixed k-means; v14 language keys are encoded text IDs 0..19, not raw Unicode; math atoms have no raw-glyph recognizer",
                "current_native": "k-means codebooks are frozen; neural VQ v0-v0.3 did not beat k-means",
            },
            "L1_partial_math_digits": {
                "passed": bool(dg.get("passed")),
                "what": "raw 8x8 handwritten digit image -> math digit atom 0..9; standalone MLP",
                "mean_holdout": dg.get("mean_holdout"),
                "scope": "partial only: digits; no operators/laws, no atom->image, not unified field",
                "file": "atom_l1_math_digits_results.json",
            },
            "L1_partial_math_operators": {
                "passed": bool(op.get("passed")),
                "what": "rendered 32x32 operator glyph -> math operator atom; font holdout",
                "mean_holdout": op.get("mean_holdout"),
                "mean_train": op.get("mean_train"),
                "scope": "partial only: + - * / =; font holdout; no digits/laws, no atom->image, not unified field",
                "file": "atom_l1_math_operators_results.json",
            },
            "L1_partial_math_operators_v2": {
                "passed": bool(op2.get("passed")),
                "what": "centered 32x32 operator glyph -> math operator atom; font holdout; small CNN",
                "mean_holdout": op2.get("mean_holdout"),
                "mean_train": op2.get("mean_train"),
                "scope": "partial only: + - * / =; font holdout; no digits/laws, no atom->image, not unified field",
                "v1_preserved": "atom_l1_math_operators_results.json",
                "file": "atom_l1_math_operators_v2_results.json",
            },
            "L1_partial_language_graphemes": {
                "passed": bool(lg.get("passed")),
                "what": "rendered Chinese grapheme glyph -> grapheme atom; font holdout; small CNN",
                "mean_holdout": lg.get("mean_holdout"),
                "mean_train": lg.get("mean_train"),
                "n_graphemes": lg.get("n_graphemes"),
                "scope": "partial only: 20 grapheme seeds; no phonology/grammar/meaning, no atom->image, not unified field",
                "file": "atom_l1_language_graphemes_results.json",
            },
            "L1_partial_language_phonology": {
                "passed": bool(ph.get("passed")),
                "what": "rendered Chinese grapheme glyph -> CC-CEDICT first-reading initial atom; font holdout; small CNN",
                "mean_holdout": ph.get("mean_holdout"),
                "mean_train": ph.get("mean_train"),
                "n_graphemes": ph.get("n_graphemes"), "n_initials": ph.get("n_initials"),
                "scope": "partial only: 20 grapheme seeds -> 14 initial classes; no final/tone/grammar/meaning, no atom->image, not unified field",
                "file": "atom_l1_language_phonology_results.json",
            },
            "L1_partial_native_reconstruction": {
                "passed": bool(nr.get("native_partial_passed")),
                "what": "raw->kmeans code->raw reconstruction; frozen K=16 codebooks",
                "rows": nr.get("rows"),
                "preview_k32_audio": nr.get("preview_k32_audio"),
                "preview_k256_audio": ak,
                "scope": "partial only: image/video/audio_music K=16; frozen codebook; preview K=32 (.241) and K=256 (.199) audio fail .13; no learned encoder; no graphic",
                "full_native_passed": False,
                "file": "atom_l1_native_reconstruction_results.json",
            },
            "L1_partial_language_tone": {
                "passed": bool(tn.get("passed")),
                "what": "rendered Chinese grapheme glyph -> CC-CEDICT first-reading tone 1..5; font holdout; small CNN",
                "mean_holdout": tn.get("mean_holdout"),
                "mean_train": tn.get("mean_train"),
                "n_graphemes": tn.get("n_graphemes"), "n_tone_classes": tn.get("n_tone_classes"),
                "scope": "partial only: 20 grapheme seeds -> 5 tone classes; no final/initial/grammar/meaning, no atom->image, not unified field",
                "file": "atom_l1_language_tone_results.json",
            },
            "L1_partial_language_final": {
                "passed": bool(fn.get("passed")),
                "what": "rendered Chinese grapheme glyph -> CC-CEDICT first-reading final atom; font holdout; small CNN",
                "mean_holdout": fn.get("mean_holdout"),
                "mean_train": fn.get("mean_train"),
                "n_graphemes": fn.get("n_graphemes"), "n_final_classes": fn.get("n_final_classes"),
                "scope": "partial only: 20 grapheme seeds -> 12 final classes; no initial/tone/grammar/meaning, no atom->image, not unified field",
                "file": "atom_l1_language_final_results.json",
            },
            "L1_partial_graphic_primitives": {
                "passed": bool(gp.get("passed")),
                "what": "synthetic rendered 6 graphic primitives -> primitive atom; holdout split; small CNN",
                "mean_holdout": gp.get("mean_holdout"),
                "mean_train": gp.get("mean_train"),
                "classes": gp.get("classes"),
                "scope": "partial only: synthetic point/line/curve/fill/layer/transform; not real graphic, no atom->image, not unified field",
                "file": "atom_l1_graphic_primitives_results.json",
            },
            "L1_unified_student": {
                "passed": bool(us.get("passed")),
                "what": "one shared CNN + 7 heads trained on digits/operators/grapheme/initial/final/tone/graphic",
                "mean": us.get("mean"),
                "params": us.get("params"),
                "criterion": us.get("criterion"),
                "scope": "standalone L1 student; NOT unified-field backbone; NOT full L1; failed thresholds",
                "file": "atom_l1_unified_student_results.json",
            },
            "L1_unified_student_v2": {
                "passed": bool(us2.get("passed")),
                "what": "same shared CNN 7 heads, 300 epochs",
                "mean": us2.get("mean"),
                "params": us2.get("params"),
                "criterion": us2.get("criterion"),
                "scope": "standalone L1 student; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v2_results.json",
            },
            "L1_unified_student_v3": {
                "passed": bool(us3.get("passed")),
                "what": "same shared CNN 7 heads, 600 epochs",
                "mean": us3.get("mean"),
                "params": us3.get("params"),
                "criterion": us3.get("criterion"),
                "scope": "standalone L1 student; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v3_results.json",
            },
            "L1_unified_student_v4": {
                "passed": bool(us4.get("passed")),
                "what": "same shared CNN 7 heads, 600 epochs + extra graphic update",
                "mean": us4.get("mean"),
                "params": us4.get("params"),
                "criterion": us4.get("criterion"),
                "scope": "standalone L1 student; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v4_results.json",
            },
            "L1_unified_student_v5": {
                "passed": bool(us5.get("passed")),
                "what": "same shared CNN 7 heads, 600 epochs + extra graphic and initial updates",
                "mean": us5.get("mean"),
                "params": us5.get("params"),
                "criterion": us5.get("criterion"),
                "scope": "standalone L1 student; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v5_results.json",
            },
            "L1_unified_student_v6": {
                "passed": bool(us6.get("passed")),
                "what": "same shared CNN 7 heads, 600 epochs + extra 3 graphic updates",
                "mean": us6.get("mean"),
                "params": us6.get("params"),
                "criterion": us6.get("criterion"),
                "scope": "standalone L1 student; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v6_results.json",
            },
            "L1_unified_student_v6_exam001_diagnostic": {
                "formal_exam": False,
                "student": ex.get("student"),
                "score": ex.get("score"),
                "max_administered": ex.get("max_administered"),
                "q12": ex.get("q12"),
                "wrong": [r["q"] for r in ex.get("rows", []) if r.get("correct") is False],
                "scope": "diagnostic only; Q1-Q11 rendered equivalents; Q12 not administered; not unified-field student; exam not used for training",
                "file": "atom_tutor_exam_001_v6_results.json",
            },
            "L1_unified_student_v7": {
                "passed": bool(us7.get("passed")),
                "what": "same shared CNN 7 heads, 600 epochs + extra 4 graphic and 1 tone update",
                "mean": us7.get("mean"),
                "params": us7.get("params"),
                "criterion": us7.get("criterion"),
                "scope": "standalone L1 student; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v7_results.json",
            },
            "L1_unified_student_v8": {
                "passed": bool(us8.get("passed")),
                "what": "shared CNN 7 heads, 600 epochs, graphic 400/class (v7 schedule)",
                "mean": us8.get("mean"),
                "params": us8.get("params"),
                "criterion": us8.get("criterion"),
                "scope": "standalone L1 student; passes its 7 fragment thresholds; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v8_results.json",
            },
            "L1_unified_student_v8_exam001_diagnostic": {
                "formal_exam": False,
                "student": ex8.get("student"),
                "score": ex8.get("score"),
                "max_administered": ex8.get("max_administered"),
                "q12": ex8.get("q12"),
                "wrong": [r["q"] for r in ex8.get("rows", []) if r.get("correct") is False],
                "student_passed_l1_preregistration": ex8.get("student_passed_l1_preregistration"),
                "scope": "diagnostic only; Q1-Q11 rendered equivalents; Q12 not administered; not unified-field student; not full L1; exam not used for training",
                "file": "atom_tutor_exam_001_v8_results.json",
            },
            "L1_unified_student_v9": {
                "passed": bool(us9.get("passed")),
                "what": "shared CNN 7 heads, 600 epochs, v8 data/schedule + extra language update",
                "mean": us9.get("mean"),
                "params": us9.get("params"),
                "criterion": us9.get("criterion"),
                "scope": "standalone L1 student; passes its 7 fragment thresholds; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v9_results.json",
            },
            "L1_unified_student_v9_exam001_diagnostic": {
                "formal_exam": False,
                "student": ex9.get("student"),
                "score": ex9.get("score"),
                "max_administered": ex9.get("max_administered"),
                "q12": ex9.get("q12"),
                "wrong": [r["q"] for r in ex9.get("rows", []) if r.get("correct") is False],
                "student_passed_l1_preregistration": ex9.get("student_passed_l1_preregistration"),
                "scope": "diagnostic only; Q1-Q11 rendered equivalents; Q12 not administered; not unified-field student; not full L1; exam not used for training",
                "file": "atom_tutor_exam_001_v9_results.json",
            },
            "L1_unified_student_v10": {
                "passed": bool(us10.get("passed")),
                "what": "shared CNN 7 heads, 900 epochs, v9 schedule/data",
                "mean": us10.get("mean"),
                "params": us10.get("params"),
                "criterion": us10.get("criterion"),
                "scope": "standalone L1 student; passes its 7 fragment thresholds; NOT unified-field backbone; NOT full L1",
                "file": "atom_l1_unified_student_v10_results.json",
            },
            "L1_partial_math_digit_recon": {
                "passed": bool(dr.get("passed")),
                "what": "digit atom 0..9 -> 8x8 raw image; standalone conditional decoder",
                "mean_holdout_mse": dr.get("mean_holdout_mse"),
                "scope": "partial only: atom->raw for digits; not unified field; not full L1",
                "file": "atom_l1_math_digit_recon_results.json",
            },
            "L1_unified_student_v10_exam001_diagnostic": {
                "formal_exam": False,
                "student": ex10.get("student"),
                "score": ex10.get("score"),
                "max_administered": ex10.get("max_administered"),
                "q12": ex10.get("q12"),
                "wrong": [r["q"] for r in ex10.get("rows", []) if r.get("correct") is False],
                "student_passed_l1_preregistration": ex10.get("student_passed_l1_preregistration"),
                "scope": "diagnostic only; Q1-Q11 rendered equivalents; Q12 not administered; not unified-field student; not full L1",
                "file": "atom_tutor_exam_001_v10_results.json",
            },
            "L1_partial_math_operator_recon": {
                "passed": bool(orr.get("passed")),
                "what": "operator atom 0..4 (+ - * / =) -> 32x32 rendered image; standalone conditional decoder",
                "mean_holdout_mse": orr.get("mean_holdout_mse"),
                "scope": "partial only: atom->raw for 5 operators; rendered font data; not unified field; not full L1",
                "file": "atom_l1_math_operator_recon_results.json",
            },
            "L1_partial_language_grapheme_recon": {
                "passed": bool(grr.get("passed")),
                "what": "20 grapheme atoms -> 32x32 rendered glyph image; standalone conditional decoder",
                "mean_holdout_mse": grr.get("mean_holdout_mse"),
                "scope": "partial only: atom->raw for 20 graphemes; not unified field; not full L1",
                "file": "atom_l1_language_grapheme_recon_results.json",
            },
            "L1_partial_graphic_primitive_recon": {
                "passed": bool(gpr.get("passed")),
                "what": "6 synthetic graphic primitive atoms -> 32x32 image; standalone conditional decoder",
                "mean_holdout_mse": gpr.get("mean_holdout_mse"),
                "scope": "partial only: atom->raw for 6 synthetic graphic primitives; failed threshold; not unified field",
                "file": "atom_l1_graphic_primitive_recon_results.json",
            },
            "L1_partial_graphic_primitive_recon_v2": {
                "passed": bool(gpr2.get("passed")),
                "what": "6 graphic primitive atoms -> 32x32 image; threshold corrected to .06/.07; standalone decoder",
                "mean_holdout_mse": gpr2.get("mean_holdout_mse"),
                "scope": "partial only: atom->raw for 6 synthetic primitives; threshold v2 .06/.07; v1 false preserved; not unified field",
                "file": "atom_l1_graphic_primitive_recon_v2_results.json",
            },
            "L2_heldout_recognition": {
                "passed": False,
                "what": "held-out atom recognition / semantic prediction, no captions",
                "evidence": "math mod10 best holdout %.4f (v19), threshold .80; v14 read 1.0 but key is encoded ID; no raw atom recognition; native no learned encoder" % best_math_hold,
            },
            "L3_rule_composition": {
                "passed": False,
                "what": "atoms compose by basic rules (arithmetic/language/native units)",
                "evidence": "v16-v27 mod10 arithmetic: train≈1, holdout 0-.65; no rule-out composition pass",
            },
            "L4_field_memory": {
                "passed": bool(v151.get("passed") and v25.get("passed")),
                "what": "read/write/writeback/state_dict in the unified field",
                "note": "v15.1 and v25 memory/state tests pass (toy), but they are token-pair memory, not evidence that atoms are learned",
                "counts_as_atom_learning": False,
                "v15_1_passed": v151.get("passed"),
                "v25_passed": v25.get("passed"),
            },
            "overall_atom_learning_passed": False,
            "first_failing_level": "L0" if not table_ok else "L1",
        },
        "capability_groups": {
            "math": {"atoms": by_domain.get("math", 0), "coverage": "13 domains: 1 seed + 12 partial; NOT full/frontier"},
            "language": {"atoms": by_domain.get("language", 0), "notes": "grapheme/phonology; raw Unicode recognizer and grammar rules not built"},
            "multimodal": {"atoms": by_domain.get("multimodal", 0), "notes": "k-means codebooks; real learned encoder missing; real graphic encoder missing"},
        },
        "field_candidate": {"v4_default_tokens": 297, "v5_candidate_tokens": v5.get("total_tokens"),
                            "v5_candidate_atoms": v5.get("atom_tokens"),
                            "v5_candidate": "candidate only; ext2 needs_review"},
        "next_required_work": [
            "freeze a capability-dependency atom list before training",
            "build raw<->atom recognizers for math/language/native inputs (learned encoder/quantizer; no caption/teacher)",
            "run held-out recognition and rule-composition tests per atom group",
            "only after L1-L3 pass, return to unified field read/write, slow loop, and 20M/500M scale"
        ],
        "no_false_claim": "Atom table existence != atom learning; 20M/500M training is NOT resumed here"
    }
    out = os.path.join(HERE, "atom_acceptance_v1_results.json")
    open(out, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out)
    print(json.dumps({k: res[k] for k in ("inventory", "acceptance_levels") if k in res}, ensure_ascii=False, indent=1)[:4000])


def _count(rows, key):
    d = {}
    for r in rows:
        v = str(r.get(key, ""))
        d[v] = d.get(v, 0) + 1
    return d


if __name__ == "__main__":
    main()
