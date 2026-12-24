# -*- coding: utf-8 -*-
"""Bridge smoke: candidate rules from the slow-loop summarizer -> ONE
UnifiedTokenField (xiangyuan candidate tokens), then one FieldModel forward and
state_dict save/load. No training, no labels; candidate rules are NOT atoms;
codes 240..247 are unused xiangyuan codes (atom table has 235 rows)."""
import json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, OFFSET, VOCAB_SIZE
from field_model import FieldModel

RESULTS = os.path.join(HERE, "real_rule_coverage_auto_v0_results.json")


def main():
    rules = json.load(open(RESULTS, encoding="utf-8"))["rules"]
    fld = UnifiedTokenField()
    for i, r in enumerate(rules):
        fld.append("xiangyuan", "candidate_rule", 240 + i)
    fld.assert_unified()
    fld_state = fld.to_state()
    field_path = os.path.join(HERE, "rule_field_bridge_v0_state.json")
    fld.save(field_path)
    fld2 = UnifiedTokenField.load(field_path)
    fld2.assert_unified()
    ids, mids = fld2.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=64)
    model.eval()
    with torch.no_grad():
        out = model(ids, mids)
    sd_path = os.path.join(HERE, "rule_field_bridge_v0_model.pt")
    torch.save(model.state_dict(), sd_path)
    model2 = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=64)
    model2.load_state_dict(torch.load(sd_path, map_location="cpu"))
    model2.eval()
    with torch.no_grad():
        out2 = model2(ids, mids)
    res = {
        "note": "bridge smoke only; candidate rules stored as xiangyuan candidate_rule tokens; "
                "codes 240..247 are unused, not validated atoms; no training; not L1/paper",
        "rules_in_field": len(rules),
        "field_summary": fld2.summary(),
        "field_tokens_roundtrip": fld2.to_state() == fld_state,
        "field_single": fld2.summary()["single_field"],
        "page_table": fld2.summary()["page_table"],
        "model": "FieldModel(vocab_size=1792, d=64)",
        "model_params": model.param_count(),
        "forward_shape": list(out.shape),
        "state_dict_roundtrip_exact": bool(torch.equal(out, out2)),
        "candidate_codes": [240 + i for i in range(len(rules))],
        "rule_kinds": [r["kind"] for r in rules],
    }
    open(os.path.join(HERE, "rule_field_bridge_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
