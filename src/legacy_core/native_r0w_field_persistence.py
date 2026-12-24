# -*- coding: utf-8 -*-
"""native_r0w_field_persistence.py: R0w — verify field_ids cross-reset persistence on R0j
3 seeds: write value, save state dict, reload into fresh model, read; then clear/rewrite.
No comments posted."""
import json, os, sys, tempfile
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r0c_field_backbone as C

OUT = os.path.join(HERE, "native_r0w_field_persistence_results.json")
DIR = os.path.join(HERE, "ckpt_r0j_3seed")
SEEDS = [20261221, 20261222, 20261223]


def acc(m):
    with torch.no_grad():
        full = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        off = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
    return round(full, 4), round(off, 4)


def main():
    res = {"note": "R0w field_ids cross-reset persistence on R0j 3 seeds; save/reload/clear/rewrite; no comments posted", "runs": []}
    for seed in SEEDS:
        m, _ = T.load_dyn(os.path.join(DIR, "seed%d.pt" % seed)); m.eval()
        before = acc(m)
        # write a known field sequence, check saved model carries it after reload
        m.field_ids = torch.tensor([N.TAG_TEXT] + list("记".encode("utf-8")) + [17, N.EOS], dtype=torch.long)
        flen = int(m.field_ids.numel())
        tmp = os.path.join(HERE, "ckpt_r0w_tmp_seed%d.pt" % seed)
        torch.save({"seed": seed, "model": m.state_dict()}, tmp)
        m2, _ = T.load_dyn(tmp); m2.eval()
        loaded_len = int(m2.field_ids.numel()); loaded_match = bool(torch.equal(m2.field_ids, m.field_ids))
        after = acc(m2)
        # clear and rewrite inside reloaded model
        m2.clear_memory(); after_clear = int(m2.field_ids.numel()); cfull, coff = acc(m2)
        m2.memorize([N.TAG_TEXT] + list("记".encode("utf-8")) + [23, N.EOS]); rlen = int(m2.field_ids.numel())
        rfull, roff = acc(m2)
        run = {"seed": seed, "before": before, "written_field_len": flen, "loaded_field_len": loaded_len,
               "loaded_field_match": loaded_match, "after_reload": after, "after_clear_len": after_clear,
               "after_clear_acc": [cfull, coff], "after_rewrite_len": rlen, "after_rewrite_acc": [rfull, roff]}
        res["runs"].append(run); print(seed, run, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
