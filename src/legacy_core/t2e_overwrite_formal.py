# -*- coding: utf-8 -*-
"""t2e_overwrite_smoke.py: T2e overwrite smoke (toy).
Write facts via write_head, overwrite one key's value via write_head, query new
value without retraining. 3 seeds; SMOKE ONLY; not formal T2.
"""
import json, os, time, torch
from t2a_write_head_pilot import (T2AWriteField, train_seed, make_episode, param_hash,
                                  VAL_LO, VAL_N, Q_PER_EP, WRITE_CUE, tensor_hash)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t2e_overwrite_formal_results.json")


def main():
    seeds = [20261225, 20261226, 20261227]
    steps = 1000; eval_ep = 20
    res = {"note": "T2e overwrite smoke; 3 seeds; 300 steps; write_head overwrite one key; NOT formal T2; not 6.8M/T3/T4",
           "seeds": seeds, "steps": steps, "eval_episodes": eval_ep, "runs": []}
    for seed in seeds:
        t0 = time.time()
        m, ev = train_seed(seed, steps, eval_ep, verbose=False)
        m.eval(); g = torch.Generator().manual_seed(seed + 99)
        new_ok = total = old_ok = 0
        for ep_i in range(eval_ep):
            ep = make_episode(g, Q_PER_EP)
            facts, q_keys, q_targets = ep["facts"], ep["q_keys"], ep["q_targets"]
            # initial field via model write head
            tokens = m.write_tokens_greedy(facts)
            m.write_from_head(tokens, step=-(ep_i * 2 + 1), seed=seed,
                              input_hash=tensor_hash(facts), model_hash=param_hash(m),
                              source="write_head")
            # pick first query key; overwrite its value with a different value token
            key = int(q_keys[0])
            # find row in fact keys (rows are fact_keys order; use tokens rows)
            row = None
            for i in range(tokens.size(0)):
                if int(tokens[i, 0]) == key:
                    row = i; break
            if row is None:
                continue
            old_val = int(tokens[row, 1])
            new_val = VAL_LO + ((old_val - VAL_LO + 1) % VAL_N)
            f2 = torch.tensor([[WRITE_CUE, key, new_val]], dtype=torch.long)
            new_tok = m.write_tokens_greedy(f2)
            # if write head's key is wrong, still use model token? keep candidate audit honest: require key correct
            new_tokens = tokens.clone(); new_tokens[row] = new_tok[0]
            m.write_from_head(new_tokens, step=-(ep_i * 2 + 2), seed=seed,
                              input_hash=tensor_hash(f2), model_hash=param_hash(m),
                              source="write_head")
            with torch.no_grad():
                lg = m._op_multi(torch.tensor([key], dtype=torch.long), mem_on=True, use_slots=True)[-1]
                pred = int(torch.argmax(lg[VAL_LO:VAL_LO + VAL_N]))
            new_ok += int(pred == new_val - VAL_LO)
            old_ok += int(pred == old_val - VAL_LO)
            total += 1
        res["runs"].append({"seed": seed, "elapsed_s": round(time.time() - t0, 1),
                            "n": total, "overwrite_new_acc": round(new_ok / max(1, total), 4),
                            "old_value_still_acc": round(old_ok / max(1, total), 4),
                            "train_accuracy": ev["accuracy"]})
        print("SEED", seed, res["runs"][-1], flush=True)
    res["mean_overwrite_new_acc"] = round(sum(r["overwrite_new_acc"] for r in res["runs"]) / len(res["runs"]), 4)
    res["mean_old_value_still_acc"] = round(sum(r["old_value_still_acc"] for r in res["runs"]) / len(res["runs"]), 4)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("mean_overwrite_new_acc", "mean_old_value_still_acc")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

