# -*- coding: utf-8 -*-
"""Move event readout into FieldModel: one field with image tokens + action
control + candidate rule symbols (NO feedback token in input; zero leakage),
attention readout + 7-class head; predict world-feedback event. Compare
full / no_image / no_rules. No manual labels; no slow loop; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_trajectory_event_v1 import scene, TARGETS, EVENT_CODES
from rule_field_bridge_v1 import encode_rule

D = 64
CLASSES = sorted(EVENT_CODES)


class EventFieldModel(nn.Module):
    def __init__(self, ncls=7):
        super().__init__()
        self.field = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
        self.attn = nn.Linear(D, 1)
        self.head = nn.Linear(D, ncls)

    def forward(self, ids, mids):
        h = self.field.encode(ids, mids)
        w = torch.softmax(self.attn(h), dim=1)
        return self.head((h * w).sum(dim=1))


def make_pre_field(obs, action, rules, cb, include_image=True, include_rules=True):
    fld = UnifiedTokenField()
    if include_image:
        for c in cb.encode(image_patches(obs, patch=4)):
            fld.append("image", "vq_patch", int(c))
    fld.append("text", "action_control", action)
    if include_rules:
        for r in rules:
            for s in encode_rule(r):
                fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    return fld


def train_eval(fields, labels, name, seed=0):
    torch.manual_seed(seed)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    lab = torch.tensor(labels, dtype=torch.long)
    perm = torch.randperm(len(fields))
    tr, te = perm[:200], perm[200:]
    model = EventFieldModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(30):
        model.train(); ep = []
        for i in range(0, 200, 16):
            idx = tr[i:i + 16]
            loss = F.cross_entropy(model(ids[idx], mids[idx]), lab[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    model.eval()
    with torch.no_grad():
        pred = model(ids[te], mids[te]).argmax(-1)
        acc = float((pred == lab[te]).float().mean())
        loss_te = float(F.cross_entropy(model(ids[te], mids[te]), lab[te]).item())
    return {"name": name, "field_tokens": len(fields[0].tokens),
            "train_loss_last": losses[-1], "test_loss": loss_te,
            "test_accuracy": acc}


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
    labels = [CLASSES.index(ev) for _, _, ev in scenes]
    out = {"note": "event readout inside FieldModel via attention; no feedback token in input; "
                   "events are world feedback; no reward/manual labels; no slow loop; not L1/paper",
           "results": {}}
    variants = {
        "full": dict(include_image=True, include_rules=True),
        "no_image": dict(include_image=False, include_rules=True),
        "no_rules": dict(include_image=True, include_rules=False),
    }
    for i, (name, kw) in enumerate(variants.items()):
        fields = [make_pre_field(o, a, rules, cb, **kw) for o, a, _ in scenes]
        out["results"][name] = train_eval(fields, labels, name, seed=i)
    open(os.path.join(HERE, "field_event_readout_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
