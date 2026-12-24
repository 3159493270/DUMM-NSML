# -*- coding: utf-8 -*-
"""tokenfield_multicycle.py: four projects (baseline / feed+educate / exam) x 4 rounds on internal UnifiedFieldCat.
All writes happen inside model.forward; no external mem.write; cat hidden after initial write.
Minimal deterministic prototype; embedding frozen (no gradient). Pre-registered: DLMPA-TokenField-MultiCycle-预注册-20261221.md."""
import json, os, sys
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import unified_field_cat as U

OUT = os.path.join(HERE, "tokenfield_multicycle_results.json")
ROUNDS = 4
MAT = U.MAT
CAT = U.CAT


def bits(path): return U.bits_from(path)
def score(logits, target):
    return U.bit_acc(logits, target)


def main():
    torch.manual_seed(20261221)
    m = U.UnifiedFieldCat()
    tasks = {"画猫": bits(CAT), "画棋": bits(os.path.join(MAT, "checker_0.png")),
             "画横": bits(os.path.join(MAT, "horizontal_0.png")), "画竖": bits(os.path.join(MAT, "vertical_0.png"))}
    # round 0: write cat once via model.forward; cat then hidden
    with torch.no_grad(): m.forward(U.PROMPT["画猫"], write_bits=tasks["画猫"])
    cat0 = score(m.forward(U.PROMPT["画猫"], mem_on=True), tasks["画猫"])
    off0 = score(m.forward(U.PROMPT["画猫"], mem_on=False), tasks["画猫"])
    records = [{"cycle": 0, "phase": "initial_cat_write", "cat_bit_acc": cat0[0], "cat_off_acc": off0[0],
                "field_tokens": m.field_size()}]
    print("init cat", cat0[0], "off", off0[0], "field", m.field_size(), flush=True)
    for cyc in range(1, ROUNDS + 1):
        # 摸底: all known tasks (current field) with mem on/off
        with torch.no_grad():
            base = {n: {"on": score(m.forward(U.PROMPT[n], mem_on=True), tasks[n])[0],
                        "off": score(m.forward(U.PROMPT[n], mem_on=False), tasks[n])[0]}
                    for n in tasks}
        # 喂养+教育: write 3 distractor memories inside forward; practice read them
        with torch.no_grad():
            for n in ["画棋", "画横", "画竖"]:
                m.forward(U.PROMPT[n], write_bits=tasks[n])
            practice = {n: score(m.forward(U.PROMPT[n], mem_on=True), tasks[n])[0] for n in tasks}
        # 考试: cat (hidden) + all tasks; no writes
        with torch.no_grad():
            exam = {n: {"on": score(m.forward(U.PROMPT[n], mem_on=True), tasks[n])[0],
                        "off": score(m.forward(U.PROMPT[n], mem_on=False), tasks[n])[0]}
                    for n in tasks}
        rec = {"cycle": cyc, "baseline": base, "practice": practice, "exam": exam,
               "cat_exam_on": exam["画猫"]["on"], "cat_exam_off": exam["画猫"]["off"],
               "field_tokens": m.field_size()}
        records.append(rec)
        print(f"cycle {cyc} baseline_cat {base['画猫']['on']} exam_cat {exam['画猫']['on']} off {exam['画猫']['off']} field {m.field_size()}", flush=True)
    res = {"note": "four projects x 4 cycles on internal UnifiedFieldCat; writes inside forward; cat hidden after cycle 0; embedding frozen; minimal no-gradient prototype",
           "pre_registration": "DLMPA-TokenField-MultiCycle-预注册-20261221.md",
           "field_tokens": m.field_size(), "state_dict_has_field_tokens": "field_tokens" in m.state_dict(),
           "records": records,
           "cat_stayed_exact": all(r.get("cat_exam_on", r.get("cat_bit_acc")) == 1.0 for r in records),
           "final_tasks": {n: score(m.forward(U.PROMPT[n], mem_on=True), tasks[n])[0] for n in tasks}}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"field_tokens": res["field_tokens"], "state_dict_has_field_tokens": res["state_dict_has_field_tokens"],
                                "cat_stayed_exact": res["cat_stayed_exact"], "final_tasks": res["final_tasks"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
