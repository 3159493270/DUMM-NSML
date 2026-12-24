# -*- coding: utf-8 -*-
"""Ablation for trajectory event prediction: full / no_rules / no_image /
shuffled_labels. One-step balanced scenes; predict feedback token from the
action position. No labels/reward beyond world feedback; no slow loop; not L1."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, OFFSET, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from rule_field_bridge_v1 import encode_rule
from field_contrastive_v1 import collect_obs
from field_trajectory_event_v1 import scene, make_field, TARGETS, EVENT_CODES

D = 64


def build_variant(obs, action, event, rules, cb, variant):
    fld = UnifiedTokenField()
    if variant != "no_image":
        for c in cb.encode(image_patches(obs, patch=4)):
            fld.append("image", "vq_patch", int(c))
    action_pos = len(fld.tokens)
    fld.append("text", "action_control", action)
    fld.append("text", "feedback_control", EVENT_CODES[event])
    if variant != "no_rules":
        for r in rules:
            for s in encode_rule(r):
                fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    return fld, action_pos


def train_eval(fields, action_pos, labels, name):
    torch.manual_seed(4)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    lab = torch.tensor(labels, dtype=torch.long)
    ap = torch.tensor(action_pos, dtype=torch.long)
    perm = torch.randperm(240)
    tr, te = perm[:200], perm[200:]
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(8):
        model.train(); ep = []
        for i in range(0, 200, 8):
            idx = tr[i:i + 8]
            logits = model(ids[idx], mids[idx])
            sel = logits[torch.arange(len(idx)), ap[idx], :]
            loss = F.cross_entropy(sel, lab[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    model.eval()
    with torch.no_grad():
        logits = model(ids[te], mids[te])
        sel = logits[torch.arange(40), ap[te], :]
        pred = sel.argmax(-1)
        acc = float((pred == lab[te]).float().mean())
        loss_te = float(F.cross_entropy(sel, lab[te]).item())
    return {"name": name, "field_tokens": len(fields[0].tokens),
            "action_pos": int(action_pos[0]), "train_loss_last": losses[-1],
            "test_loss": loss_te, "test_accuracy": acc, "train_loss_by_epoch": losses}


def main():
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
    labels = [OFFSET["text"] + EVENT_CODES[ev] for _, _, ev in scenes]
    out = {"note": "event-prediction ablation; world feedback tokens only; no reward/manual labels; "
                   "no slow loop; candidate symbols not atoms; not L1/paper", "results": {}}
    for variant in ("full", "no_rules", "no_image", "shuffle_labels"):
        fields = []; aps = []
        for obs, a, ev in scenes:
            f, p = build_variant(obs, a, ev, rules, cb, variant)
            fields.append(f); aps.append(p)
        labs = labels
        if variant == "shuffle_labels":
            r = np.random.default_rng(99).permutation(240)
            labs = [labels[i] for i in r]
        out["results"][variant] = train_eval(fields, aps, labs, variant)
    open(os.path.join(HERE, "field_trajectory_event_ablation_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
