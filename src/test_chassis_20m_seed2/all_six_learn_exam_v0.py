# -*- coding: utf-8 -*-
"""边学边考：all-six state-summary 课程，训练到 300/600/900 步各考一次
试卷 v0；记录六场识别/反事实通过数。目标仍是 state-summary，不是 raw 卷。"""
import io, json, contextlib
import all_six_rawstate_norm_v0 as tr
import xiangyuan_exam_v0 as ex

ROUNDS = [300, 600, 900]
rows = []
for steps in ROUNDS:
    with contextlib.redirect_stdout(io.StringIO()):
        tr.main(steps)
        ex.main()
    r = json.load(open(r"G:\DSH RUN\v41_nsml_min\test_chassis_20m_seed2\xiangyuan_exam_v0_results.json", encoding="utf-8"))
    per = {k: {"recognition_pass": v["recognition_pass"], "counterfactual_pass": v["counterfactual_pass"], "n": v["n"]}
           for k, v in r["per_course"].items()}
    rows.append({"steps": steps, "per_course": per})
    print("STEPS", steps, json.dumps(per, ensure_ascii=False), flush=True)
out = {"note": "learn-then-exam loop on all-six state-summary target; not raw exam; not 相元", "results": rows}
open(r"G:\DSH RUN\v41_nsml_min\test_chassis_20m_seed2\all_six_learn_exam_v0_results.json", "w", encoding="utf-8").write(
    json.dumps(out, ensure_ascii=False, indent=1))
