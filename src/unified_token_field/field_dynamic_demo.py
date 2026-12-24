# -*- coding: utf-8 -*-
"""Fast/slow dynamic-synapse smoke on the unified field loop (v0).
Fast = online Hebbian update; Slow = replay/consolidation update; both buffers in
state_dict. Random init, no training, no capability; no per-modality page table."""
import hashlib, json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField
from field_loop import FieldLoop


def model_hash(loop):
    h = hashlib.sha256()
    for k, v in sorted(loop.model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(2); torch.manual_seed(0)
    fld = UnifiedTokenField.load(os.path.join(HERE, "atom_field.json"))
    loop = FieldLoop(d=48, max_len=4096)
    loop.load_field(fld)
    base0 = model_hash(loop)
    fast0 = float(loop.fast.norm()); slow0 = float(loop.slow.norm())
    read0, attn0 = loop.read()
    f1 = loop.fast_update()
    slow_after_fast = float(loop.slow.norm())
    fast_snapshot = loop.fast.detach().clone()
    read1, _ = loop.read()
    s1 = loop.slow_replay()
    fast_after_slow = float(loop.fast.detach().norm())
    fast_unchanged_by_slow = bool(torch.equal(fast_snapshot, loop.fast))
    commit = loop.commit_write(None, threshold=0.0)
    n_after = int(loop.state.field_len.item())
    f2 = loop.fast_update()
    base1 = model_hash(loop)
    # state_dict reload (tokens + fast/slow + model)
    p = os.path.join(HERE, "field_dynamic_state.pt")
    torch.save(loop.state_dict(), p)
    loop2 = FieldLoop(d=48, max_len=4096)
    loop2.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    reload_exact = bool(
        torch.equal(loop.state.token_ids, loop2.state.token_ids) and
        torch.equal(loop.state.modality_ids, loop2.state.modality_ids) and
        torch.equal(loop.fast, loop2.fast) and torch.equal(loop.slow, loop2.slow) and
        int(loop.state.field_len.item()) == int(loop2.state.field_len.item()))
    res = {
        "prototype": "unified_field_loop_v0 + fast/slow dynamic synapses",
        "status": "mechanism smoke only; random init; NOT trained; NOT capability; no truth gate",
        "single_field": True, "page_table": False, "nsml_pages": False,
        "fast0_norm": round(fast0, 6), "slow0_norm": round(slow0, 6),
        "fast_after_update_norm": round(f1, 6),
        "slow_after_fast_norm": round(slow_after_fast, 6),
        "slow_after_replay_norm": round(s1, 6),
        "fast_after_slow_norm": round(fast_after_slow, 6),
        "fast_second_update_norm": round(f2, 6),
        "fast_changed": bool(f1 > 0 and f2 > 0),
        "slow_unchanged_by_fast": bool(slow_after_fast == slow0),
        "fast_unchanged_by_slow": fast_unchanged_by_slow,
        "slow_changed_by_replay": bool(s1 > 0),
        "base_params_unchanged": bool(base0 == base1),
        "read_diff_norm": round(float((read1 - read0).norm()), 6),
        "read_attn_sum": round(float(attn0.sum()), 5),
        "commit": commit, "field_len_after": n_after,
        "reload_exact": reload_exact,
        "state_dict_has_dynamic_state": sorted([k for k in loop.state_dict().keys()
                                                if k in ("fast", "slow") or k.startswith("state.")]),
        "note": "Fast online update changes only fast; slow replay changes only slow; base model params unchanged; state in state_dict; random smoke, not training, no page table, no release."
    }
    open(os.path.join(HERE, "field_dynamic_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))
    ok = (res["fast_changed"] and res["slow_unchanged_by_fast"] and res["fast_unchanged_by_slow"]
          and res["slow_changed_by_replay"] and res["base_params_unchanged"] and reload_exact
          and n_after == 202)
    if not ok: raise SystemExit(1)


if __name__ == "__main__":
    main()
