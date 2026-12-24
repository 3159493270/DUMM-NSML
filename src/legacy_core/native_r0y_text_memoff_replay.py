# -*- coding: utf-8 -*-
"""native_r0y_text_memoff_replay.py: R0y — after R0j, replay old text with field cleared
before each chunk (text-memoff), sweep 40/80 steps, check field recall + text CE. No comments."""
import json, os, sys, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r0d_field_replay as R0d
import native_r0c_field_backbone as C

OUT = os.path.join(HERE, "native_r0y_text_memoff_replay_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def rec(m):
    with torch.no_grad():
        full = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        off = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
    return round(full, 4), round(off, 4)


def main():
    text = torch.tensor(R0d.text_stream(), dtype=torch.long)
    res = {"note": "R0y text replay with field cleared per chunk after R0j; 40/80 steps; 3 seeds; no comments posted", "runs": []}
    for seed in SEEDS:
        for steps in (40, 80):
            torch.manual_seed(seed); random.seed(seed)
            m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
            before = {"field": rec(m), "text_full": R2.text_ce(m, True, True), "text_memoff": R2.text_ce(m, False, True)}
            m.train(); opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; pos = 0; losses = []
            for step in range(1, steps + 1):
                if pos + 64 > len(text): pos = 0
                m.field_ids = torch.zeros(0, dtype=torch.long)
                ch = text[pos:pos + 64]; pos += 64
                lg, tg = m.train_chunk(ch); loss = F.cross_entropy(lg, tg)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
                losses.append(float(loss.detach()))
            m.eval()
            after = {"field": rec(m), "text_full": R2.text_ce(m, True, True), "text_memoff": R2.text_ce(m, False, True)}
            run = {"seed": seed, "steps": steps, "before": before, "after": after,
                   "active": int(m.dyn_active.sum()), "last20_loss": round(sum(losses[-20:]) / 20, 4)}
            res["runs"].append(run); print(seed, steps, before, "->", after, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
