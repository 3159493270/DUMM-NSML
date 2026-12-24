# -*- coding: utf-8 -*-
"""Does writeback change the next readout? Load the trained event model, take
the same 40 test fields, append predicted feedback_control token to each, then
re-run attention readout and compare accuracy/confidence. No training; no slow loop."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_trajectory_event_v1 import scene, TARGETS, EVENT_CODES
from field_event_readout_v0 import EventFieldModel, make_pre_field, CLASSES

D = 64


def main():
    torch.manual_seed(5)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rng = np.random.default_rng(20261300)
    scenes = []
    for target in TARGETS:
        for _ in range(30):
            scenes.append(scene(target, rng))
    labels = [CLASSES.index(ev) for _, _, ev in scenes]
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    model = EventFieldModel()
    model.load_state_dict(torch.load(os.path.join(HERE, "field_event_writeback_v0_model.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()
    perm = torch.randperm(240)
    te = perm[200:]
    ids = torch.cat([fields[i].to_tensors()[0] for i in te.tolist()], 0)
    mids = torch.cat([fields[i].to_tensors()[1] for i in te.tolist()], 0)
    lab = torch.tensor([labels[i] for i in te.tolist()], dtype=torch.long)
    with torch.no_grad():
        logits = model(ids, mids)
        prob = torch.softmax(logits, -1)
        conf0, pred0 = prob.max(-1)
        acc0 = float((pred0 == lab).float().mean())
    for j, i in enumerate(te.tolist()):
        code = EVENT_CODES[CLASSES[int(pred0[j])]]
        fields[i].append("text", "feedback_control", code)
        fields[i].assert_unified()
    ids2 = torch.cat([fields[i].to_tensors()[0] for i in te.tolist()], 0)
    mids2 = torch.cat([fields[i].to_tensors()[1] for i in te.tolist()], 0)
    with torch.no_grad():
        logits2 = model(ids2, mids2)
        prob2 = torch.softmax(logits2, -1)
        conf1, pred1 = prob2.max(-1)
        acc1 = float((pred1 == lab).float().mean())
    changed = int((pred1 != pred0).sum())
    res = {
        "note": "writeback effect check; writeback = predicted feedback token appended to same field; "
                "no training here; no slow loop; not L1/paper",
        "test_n": len(te), "test_accuracy_before": acc0, "test_accuracy_after": acc1,
        "mean_confidence_before": float(conf0.mean()),
        "mean_confidence_after": float(conf1.mean()),
        "predictions_changed": changed,
    }
    open(os.path.join(HERE, "field_event_writeback_effect_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
