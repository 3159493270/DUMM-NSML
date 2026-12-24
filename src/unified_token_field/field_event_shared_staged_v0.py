# -*- coding: utf-8 -*-
"""Two-stage shared FieldModel: stage 1 train base 5-class head on base-only
OOD 300; freeze FieldModel/attention/base head; stage 2 train fall head on
balanced curriculum 480. Test on balanced 3-5 OOD 240. Tests whether a shared
field can serve base+fall without 11-task collapse. No slow loop; not L1."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS
from field_event_ood_balanced_v0 import scene_bal
from field_event_hier_action_v0 import HierActionModel, build

D = 64
BASES = ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]


def main():
    torch.manual_seed(43)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rngb = np.random.default_rng(20271001)
    base_tr = []
    for b in BASES:
        for _ in range(60):
            o, a, actual = scene_bal(b, rngb)
            base_tr.append((o, a, actual))
    cur_tr, _ = make_data(48, 20265001)
    rngt = np.random.default_rng(20269000)
    te_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rngt)
            te_scenes.append((o, a, actual))
    bt_ids, bt_mids, bt_act, bt_base, _, _ = build(base_tr, rules, cb)
    cu_ids, cu_mids, cu_act, _, cu_fall, _ = build(cur_tr, rules, cb)
    te_ids, te_mids, te_act, te_base, te_fall, te_ev = build(te_scenes, rules, cb)
    model = HierActionModel()
    # stage 1: base head only
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(20):
        model.train()
        lb, lf = model(bt_ids, bt_mids, bt_act)
        loss = F.cross_entropy(lb, bt_base)
        opt.zero_grad(); loss.backward(); opt.step()
    # freeze field/attn/base head; train only fall head
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("head_fall")
    opt2 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for epoch in range(20):
        model.train()
        lb, lf = model(cu_ids, cu_mids, cu_act)
        loss = F.cross_entropy(lf, cu_fall)
        opt2.zero_grad(); loss.backward(); opt2.step()
    model.eval()
    with torch.no_grad():
        lb, lf = model(te_ids, te_mids, te_act)
        pb = lb.argmax(-1); pf = lf.argmax(-1)
        base_acc = float((pb == te_base).float().mean())
        fall_acc = float((pf == te_fall).float().mean())
        combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
        event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
    res = {
        "note": "staged shared FieldModel: base head first, freeze field, then fall head; "
                "base OOD 300 + curriculum 480 / balanced OOD 240; no slow loop; not L1/paper",
        "test_base_accuracy": base_acc, "test_fall_accuracy": fall_acc,
        "test_combined_event_accuracy": event_acc,
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_shared_staged_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
