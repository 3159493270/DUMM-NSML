# -*- coding: utf-8 -*-
"""native_r0_memory_field.py: R0 verification — internal field_ids persistent memory write/read,
cross-reset via checkpoint, and full vs memoff memory probe on the SAME NativeFieldDyn.
No external mem.write; writes via model.memorize; reads via model._ctx(mem_on)."""
import json, os, sys, copy, tempfile
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T

OUT = os.path.join(HERE, "native_r0_memory_field_results.json")
CKPT = os.path.join(HERE, "ckpt_other_media", "seed20261221_trained.pt")
CHUNK, CONTEXT = 64, 64


def probe_set(n=40):
    seqs = [s for s in N.build_train() if len(s) >= 128]
    probes = []
    for s in seqs[:n]:
        probes.append((s[:CHUNK], s[CHUNK:2 * CHUNK]))
    return probes


def eval_probe(m, mem_seq, chunk, mem_on):
    m.eval()
    m.field_ids = torch.tensor(mem_seq, dtype=torch.long)
    with torch.no_grad():
        lg, tg = m.eval_chunk(torch.tensor(chunk, dtype=torch.long), mem_on=mem_on)
        return float(F.cross_entropy(lg, tg)), float((lg.argmax(-1) == tg).float().mean()), lg


def main():
    m, ck = T.load_dyn(CKPT)
    probes = probe_set(40)
    print("loaded", CKPT, "active", int(m.dyn_active.sum()), "probes", len(probes), flush=True)

    # API write + state_dict + cross-reset (save/load checkpoint)
    m.clear_memory(); api_n = m.memorize(probes[0][0])
    tmp = os.path.join(HERE, "ckpt_r0_probe.pt")
    torch.save({"model": m.state_dict()}, tmp)
    m2, _ = T.load_dyn(tmp)
    persisted = bool(torch.equal(m2.field_ids.cpu(), m.field_ids.cpu()))
    os.remove(tmp)

    full_ce = []; off_ce = []; full_acc = []; off_acc = []; logit_diffs = []
    for mem_seq, chunk in probes:
        f_ce, f_acc, f_lg = eval_probe(m, mem_seq, chunk, True)
        o_ce, o_acc, _ = eval_probe(m, mem_seq, chunk, False)
        full_ce.append(f_ce); off_ce.append(o_ce); full_acc.append(f_acc); off_acc.append(o_acc)
        logit_diffs.append(float((f_lg - eval_probe(m, mem_seq, chunk, False)[2]).abs().mean()))
    res = {"note": "R0: field_ids persistent memory on same NativeFieldDyn; cross-reset save/load; full vs memoff memory probe; no external mem.write; no training",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()),
           "memory_api": {"write_tokens": api_n, "field_ids_in_state_dict": "field_ids" in m.state_dict(),
                          "persisted_after_reload": persisted},
           "probe": {"n": len(probes), "context": CONTEXT,
                     "full_ce": round(sum(full_ce) / len(full_ce), 4),
                     "memoff_ce": round(sum(off_ce) / len(off_ce), 4),
                     "full_minus_memoff_ce": round((sum(full_ce) - sum(off_ce)) / len(off_ce), 4),
                     "full_acc": round(sum(full_acc) / len(full_acc), 4),
                     "memoff_acc": round(sum(off_acc) / len(off_acc), 4),
                     "full_minus_memoff_acc": round((sum(full_acc) - sum(off_acc)) / len(off_acc), 4),
                     "logit_mean_abs_diff": round(sum(logit_diffs) / len(logit_diffs), 6)}
           }
    # logit diff recomputation slower? already eval twice; fine
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
