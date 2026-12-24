# -*- coding: utf-8 -*-
"""native_r0x_persist_replay.py: R0x — after R0j save/reload, run 80 text-replay steps and
check field recall + text CE remain. 3 seeds; no comment writes."""
import json, os, sys, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r0d_field_replay as R0d
import native_r0c_field_backbone as C

OUT = os.path.join(HERE, "native_r0x_persist_replay_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def rec(m):
    with torch.no_grad():
        full = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        off = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
    return round(full, 4), round(off, 4)


def main():
    text = torch.tensor(R0d.text_stream(), dtype=torch.long)
    res = {"note": "R0x R0j save/reload then 80 text replay: field recall/text CE; 3 seeds; no comments posted", "runs": []}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        m0, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed))
        tmp = os.path.join(HERE, "ckpt_r0x_tmp_%d.pt" % seed)
        torch.save({"seed": seed, "model": m0.state_dict()}, tmp)
        m, _ = T.load_dyn(tmp); m.eval()
        before = {"field": rec(m), "text": R2.text_ce(m, True, True)}
        # 80 text replay steps after reload
        m.train(); opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; pos = 0; losses = []
        for step in range(1, 81):
            if pos + 64 > len(text): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
            ch = text[pos:pos + 64]; pos += 64
            lg, tg = m.train_chunk(ch); loss = F.cross_entropy(lg, tg)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
            losses.append(float(loss.detach()))
        m.eval()
        after = {"field": rec(m), "text": R2.text_ce(m, True, True)}
        run = {"seed": seed, "before": before, "after": after, "active": int(m.dyn_active.sum()),
               "last50_loss": round(sum(losses[-50:]) / 50, 4)}
        res["runs"].append(run); print(seed, run, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
