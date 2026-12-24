# -*- coding: utf-8 -*-
"""Test-chassis hand/brake prototype for seed2.
Hand = NSML page append via T3UQVec.run(write_nsml=True).
Brake = confidence gate min(max softmax(mem), max softmax(class)) >= threshold.
NOTE: brake is confidence gate, NOT a truth verifier; factory hand/brake not built."""
import torch
import torch.nn.functional as F


def gate_of(model, ep, control="full", threshold=0.9):
    model.eval()
    with torch.no_grad():
        o = model.run(ep, control)
        mem_conf = float(F.softmax(o["mem_logits"], dim=-1).max())
        cls_conf = float(F.softmax(o["class_logits"], dim=-1).max())
        gate = min(mem_conf, cls_conf)
        return {"gate": round(gate, 4), "pass": bool(gate >= threshold),
                "mem_conf": round(mem_conf, 4), "class_conf": round(cls_conf, 4)}


def hand_write(model, ep):
    model.eval()
    before = int(model.nsml_count.item())
    with torch.no_grad():
        o = model.run(ep, "full", write_nsml=True)
    after = int(model.nsml_count.item())
    return {"count_before": before, "count_after": after,
            "written_page": before if after == before + 1 else None,
            "mem_pred": int(o["mem_logits"].argmax(-1).item())}
