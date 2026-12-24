# -*- coding: utf-8 -*-
"""Structured bridge v1: expand each candidate rule into a sequence of
xiangyuan candidate symbols in ONE UnifiedTokenField (not one token/rule).
Codes 235..255 are unused xiangyuan codes (atom table has 235 rows, 0..234);
they are candidate grammar symbols, NOT validated atoms. No training; no labels;
not L1/paper. FieldModel forward + state_dict save/load smoke."""
import json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, OFFSET, VOCAB_SIZE
from field_model import FieldModel

# candidate grammar symbol table (unused xiangyuan codes 235..255)
SYM = {
    "RULE_START": 235, "RULE_END": 236, "PUSH": 237, "FALL": 238,
    "FRONT": 239, "BEYOND": 240, "THEN": 241, "TRUE": 242, "FALSE": 243,
    "NONE": 244, "LIGHT": 245, "HEAVY": 246, "FREE": 247, "BLOCKED": 248,
    "BLOCKED_HEAVY": 249, "PUSHED": 250, "NO_BLOCK": 251, "REMOVED": 252,
    "FLOOR": 253, "AGENT": 254, "ROOT": 255,
}
OUTCOME = {"no_block": "NO_BLOCK", "blocked_heavy": "BLOCKED_HEAVY",
           "pushed": "PUSHED", "blocked": "BLOCKED"}
SUPPORT = {"floor": "FLOOR", "agent": "AGENT", "none": "NONE"}


def encode_rule(r):
    seq = [SYM["RULE_START"]]
    if r["kind"] == "push":
        seq += [SYM["PUSH"], SYM["FRONT"], SYM[r["when"]["front"].upper()]]
        if "beyond_free" in r["when"]:
            seq += [SYM["BEYOND"], SYM["FREE"] if r["when"]["beyond_free"] else SYM["BLOCKED"]]
        seq += [SYM["THEN"], SYM[OUTCOME[r["then"]]]]
    elif r["kind"] == "fall":
        if "support" in r["when"]:
            seq += [SYM["FALL"], SYM[SUPPORT[r["when"]["support"]]]]
        elif "support_removed_by_push" in r["when"]:
            seq += [SYM["FALL"], SYM["REMOVED"]]
        seq += [SYM["THEN"], SYM["TRUE"] if r["then"] else SYM["FALSE"]]
    else:
        raise ValueError(r["kind"])
    seq.append(SYM["RULE_END"])
    return seq


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    fld = UnifiedTokenField()
    spans = []
    for i, r in enumerate(rules):
        start = len(fld.tokens)
        for code in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", code)
        spans.append({"rule_index": i, "kind": r["kind"], "start": start,
                      "end": len(fld.tokens)})
    fld.assert_unified()
    field_state = fld.to_state()
    field_path = os.path.join(HERE, "rule_field_bridge_v1_state.json")
    fld.save(field_path)
    fld2 = UnifiedTokenField.load(field_path); fld2.assert_unified()
    ids, mids = fld2.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=64)
    model.eval()
    with torch.no_grad():
        out = model(ids, mids)
    sd_path = os.path.join(HERE, "rule_field_bridge_v1_model.pt")
    torch.save(model.state_dict(), sd_path)
    model2 = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=64)
    model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    model2.eval()
    with torch.no_grad():
        out2 = model2(ids, mids)
    res = {
        "note": "structured candidate-rule token bridge; codes 235..255 are unused xiangyuan codes, "
                "candidate grammar symbols not atoms; no training; not L1/paper",
        "rules": len(rules), "field_tokens": len(fld2.tokens),
        "field_summary": fld2.summary(),
        "spans": spans,
        "field_roundtrip": fld2.to_state() == field_state,
        "symbol_table": SYM,
        "model": "FieldModel(vocab_size=1792, d=64)", "model_params": model.param_count(),
        "forward_shape": list(out.shape),
        "state_dict_roundtrip_exact": bool(torch.equal(out, out2)),
    }
    open(os.path.join(HERE, "rule_field_bridge_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
