# -*- coding: utf-8 -*-
"""Field loop smoke: same field -> read attention -> differentiable write head/gate
-> commit append -> state_dict reload. Random init; NOT trained; NOT capability."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField
from field_loop import FieldLoop


def main():
    torch.set_num_threads(2); torch.manual_seed(0)
    fld = UnifiedTokenField.load(os.path.join(HERE, "atom_field.json"))
    n_before = len(fld.tokens)
    loop = FieldLoop(d=48, max_len=4096)
    loop.load_field(fld)
    read_vec, attn = loop.read()
    logits, gate, conf = loop.propose_write()
    target = torch.tensor(int(loop.state.token_ids[n_before - 1]), dtype=torch.long)
    loss = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0)) + gate * 0.0
    loss.backward()
    write_grad_ok = bool(loop.write_head.weight.grad is not None and
                         torch.isfinite(loop.write_head.weight.grad).all() and
                         loop.write_gate.weight.grad is not None and
                         torch.isfinite(loop.write_gate.weight.grad).all())
    grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in loop.parameters())
    write_res = loop.commit_write(None, threshold=0.0, gate=gate.detach(), conf=conf.detach())
    n_after = int(loop.state.field_len.item())
    # reload full state_dict (model + tokens/modalities/len + heads)
    sd_path = os.path.join(HERE, "field_loop_state.pt")
    torch.save(loop.state_dict(), sd_path)
    loop2 = FieldLoop(d=48, max_len=4096)
    loop2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    reload_exact = bool(torch.equal(loop.state.token_ids, loop2.state.token_ids) and
                        torch.equal(loop.state.modality_ids, loop2.state.modality_ids) and
                        int(loop.state.field_len.item()) == int(loop2.state.field_len.item()))
    field_after = loop2.state.to_field()
    res = {
        "prototype": "unified_field_loop_v0",
        "status": "protocol/smoke only; random init; NOT trained; NOT capability; confidence/gate not truth",
        "single_field": True, "page_table": False, "nsml_pages": False,
        "field_len_before": n_before, "field_len_after": n_after,
        "read_vec_norm": round(float(read_vec.norm()), 5),
        "read_attn_sum": round(float(attn.sum()), 5),
        "write_proposal": {"token_id": int(logits.argmax()), "confidence": round(float(conf), 6),
                           "gate": round(float(gate), 6), "loss": round(float(loss.item()), 5)},
        "write_grads_finite": write_grad_ok,
        "all_used_grads_finite": grads_ok,
        "commit": write_res,
        "state_dict_has_field_state": sorted([k for k in loop.state_dict().keys() if k.startswith("state.")]),
        "reload_exact": reload_exact,
        "reloaded_field_len": len(field_after.tokens),
        "note": "Read attention over the same field; write head+gate are nn.Linear/sigmoid (differentiable); commit appends to same field; threshold 0.0 only to exercise commit; no page table; no release."
    }
    open(os.path.join(HERE, "field_loop_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))
    if not (write_grad_ok and grads_ok and reload_exact and n_after == n_before + 1):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
