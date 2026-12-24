# -*- coding: utf-8 -*-
"""t2d_cross_session_smoke.py: T2d cross-session state_dict smoke.
Train T2A write head briefly, write facts via write_head, save state_dict,
new model load state_dict, query; no retrain. SMOKE ONLY; not formal T2.
"""
import json, os, time, torch
import torch.nn.functional as F
from t2a_write_head_pilot import (T2AWriteField, train_seed, make_episode, param_hash,
                                  VAL_LO, VAL_N, Q_PER_EP, WRITE_CUE)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t2d_cross_session_formal_results.json")


def main():
    seeds = [20261225, 20261226, 20261227]
    steps = 1000
    eval_ep = 20
    res = {"note": "T2d cross-session state_dict smoke; 3 seeds; 200 steps; NOT formal T2; no T3/T4",
           "steps": steps, "eval_episodes": eval_ep, "seeds": seeds, "runs": []}
    for seed in seeds:
        t0 = time.time()
        m, ev = train_seed(seed, steps, eval_ep, verbose=False)
        m.eval()
        param_before = param_hash(m)
        # evaluate model write; save/load state_dict after each episode write
        g = torch.Generator().manual_seed(seed + 99)
        correct = total = 0
        state_has_field = False; state_load_ok = 0; field_match = 0; param_same = 0
        for ep_i in range(eval_ep):
            ep = make_episode(g, Q_PER_EP)
            facts, q_keys, q_targets = ep["facts"], ep["q_keys"], ep["q_targets"]
            tokens = m.write_tokens_greedy(facts)
            m.write_from_head(tokens, step=-(ep_i + 1), seed=seed,
                              input_hash="smoke", model_hash=param_hash(m), source="write_head")
            sd = m.state_dict()
            state_has_field = any("field_ids" in k for k in sd.keys())
            m2 = T2AWriteField()
            # state_dict contains the variable-length field_ids buffer; allocate same shape first
            m2._set_field_guarded(torch.zeros_like(m.field_ids))
            m2.load_state_dict(sd)
            m2.eval()
            state_load_ok += 1
            if torch.equal(m.field_ids, m2.field_ids): field_match += 1
            if param_hash(m) == param_hash(m2): param_same += 1
            with torch.no_grad():
                for j in range(Q_PER_EP):
                    lg = m2._op_multi(q_keys[j:j + 1], mem_on=True, use_slots=True)[-1]
                    pred = int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]))
                    correct += int(pred == int(q_targets[j]))
                    total += 1
        res["runs"].append({
            "seed": seed, "elapsed_s": round(time.time() - t0, 1),
            "state_has_field_ids": bool(state_has_field),
            "state_load_ok": state_load_ok, "eval_episodes": eval_ep,
            "param_hash_before": param_before, "param_same_after_load": param_same,
            "field_equal_after_load": field_match,
            "cross_session_acc": round(correct / max(1, total), 4),
            "n": total, "train_accuracy": ev["accuracy"],
            "train_audit": ev["audit"],
        })
        print("SEED", seed, "cross", res["runs"][-1]["cross_session_acc"],
              "field", field_match, "param_same", param_same, flush=True)
    res["mean_cross_session_acc"] = round(sum(r["cross_session_acc"] for r in res["runs"]) / len(res["runs"]), 4)
    res["all_state_has_field_ids"] = all(r["state_has_field_ids"] for r in res["runs"])
    res["all_param_unchanged_by_load"] = all(r["param_same_after_load"] == r["eval_episodes"] for r in res["runs"])
    res["all_field_equal_after_load"] = all(r["field_equal_after_load"] == r["eval_episodes"] for r in res["runs"])
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("mean_cross_session_acc", "all_state_has_field_ids", "all_param_unchanged_by_load", "all_field_equal_after_load")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

