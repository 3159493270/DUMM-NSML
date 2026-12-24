# -*- coding: utf-8 -*-
"""E4 最小回归：读写各 1 条 + 形状/梯度/词表扩展检查。"""
import json, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e4_memory_adapter import MemoryReadGate, WriteHead, extend_vocab_meta, trust_filter, replay_loss

OUT = os.path.join(HERE, "e4_regression_results.json")


def main():
    torch.manual_seed(0)
    B, L, M, D = 2, 5, 3, 32
    hidden = torch.randn(B, L, D, requires_grad=True)
    memory = torch.randn(B, M, D)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    gate = MemoryReadGate(D); out, g, att = gate(hidden, memory, mask)
    out.sum().backward()
    read_ok = bool(out.shape == (B, L, D) and g.shape == (B, L, 1) and att.shape == (B, L, M) and
                   hidden.grad is not None and float(hidden.grad.abs().sum()) > 0)
    wh = WriteHead(D, 256)
    logits = wh(out[:, -1, :])
    write_ok = bool(logits.shape == (B, 256))
    meta = extend_vocab_meta(32000)
    tf = trust_filter([{"id": "a", "trust": 0.9}, {"id": "b", "trust": 0.2}], 0.5)
    rl = replay_loss([{"id": "a", "trust": 0.9}], None)
    res = {"note": "E4 interface skeleton regression; not a real large model/AGI",
           "read_gate_ok": read_ok, "read_shape": list(out.shape), "gate_shape": list(g.shape),
           "att_shape": list(att.shape), "write_head_ok": write_ok, "write_logits_shape": list(logits.shape),
           "vocab_extend": meta, "trust_filter_kept": [b["id"] for b in tf], "replay_skeleton": rl,
           "passed": bool(read_ok and write_ok and meta["new_vocab"] == 32064)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
