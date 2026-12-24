# -*- coding: utf-8 -*-
"""Dual-branch tokenizer: separate grayscale k-means (k=16, 120 tokens) and
RGB k-means (k=16, 120 tokens) in the same field (297 tokens total), instead of
one fused 64-dim patch codebook. Same hierarchical action readout and OOD test."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS
from field_event_pairs_v0 import BASES
from field_event_ood_balanced_v0 import scene_bal
from field_event_hier_action_v0 import HierActionModel
from field_event_rgb_patch_v0 import rgb_patches
from rule_field_bridge_v1 import encode_rule

D = 64


def make_field(obs, action, rules, cg, cr):
    fld = UnifiedTokenField()
    for c in cg.encode(image_patches(obs, patch=4)):
        fld.append("image", "vq_patch_gray", int(c))
    for c in cr.encode(rgb_patches(obs, patch=4)):
        fld.append("image", "vq_patch_rgb", int(c))
    fld.append("text", "action_control", action)
    for r in rules:
        for s in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    return fld


def build(scenes, rules, cg, cr):
    fields = [make_field(o, a, rules, cg, cr) for o, a, _ in scenes]
    acts = F.one_hot(torch.tensor([a for _, a, _ in scenes], dtype=torch.long), 5).float()
    evs = [ev for _, _, ev in scenes]
    base_lab = torch.tensor([BASES.index(ev.replace("+fall", "")) for ev in evs], dtype=torch.long)
    fall_lab = torch.tensor([1 if ev.endswith("+fall") else 0 for ev in evs], dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    return ids, mids, acts, base_lab, fall_lab, evs


def main():
    torch.manual_seed(22)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    Xg = np.vstack([image_patches(im, patch=4) for im in all_obs])
    Xc = np.vstack([rgb_patches(im, patch=4) for im in all_obs])
    cg = KMeansCodebook(k=16, seed=20261010).fit(Xg, iters=30)
    cr = KMeansCodebook(k=16, seed=20261010).fit(Xc, iters=30)
    tr_scenes, _ = make_data(48, 20265001)
    rng = np.random.default_rng(20269000)
    te_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rng)
            te_scenes.append((o, a, actual))
    tr_ids, tr_mids, tr_act, tr_base, tr_fall, _ = build(tr_scenes, rules, cg, cr)
    te_ids, te_mids, te_act, te_base, te_fall, te_ev = build(te_scenes, rules, cg, cr)
    model = HierActionModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        model.train()
        for i in range(0, len(tr_ids), 16):
            lb, lf = model(tr_ids[i:i + 16], tr_mids[i:i + 16], tr_act[i:i + 16])
            loss = F.cross_entropy(lb, tr_base[i:i + 16]) + F.cross_entropy(lf, tr_fall[i:i + 16])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        lb, lf = model(te_ids, te_mids, te_act)
        pb = lb.argmax(-1); pf = lf.argmax(-1)
        base_acc = float((pb == te_base).float().mean())
        fall_acc = float((pf == te_fall).float().mean())
        combined = [BASES[int(b)] + ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
        event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
        recalls = {}
        for e in EVENTS:
            m = [i for i, v in enumerate(te_ev) if v == e]
            recalls[e] = float(np.mean([combined[i] == e for i in m]))
    res = {
        "note": "dual-branch gray/RGB k-means tokens in one field; hierarchical action readout; "
                "balanced curriculum 480 / balanced 3-5 OOD 240; no slow loop; not L1/paper",
        "field_tokens": len(tr_ids[0]),
        "kmeans": {"gray_k": 16, "rgb_k": 16, "gray_mse": round(cg.mse(Xg), 5),
                   "rgb_mse": round(cr.mse(Xc), 5)},
        "test_base_accuracy": base_acc, "test_fall_accuracy": fall_acc,
        "test_combined_event_accuracy": event_acc,
        "per_event_recall": recalls,
        "train_n": 480, "test_n": 240,
        "model_params": sum(p.numel() for p in model.parameters()),
    }
    open(os.path.join(HERE, "field_event_dual_token_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
