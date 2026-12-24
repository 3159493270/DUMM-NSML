# -*- coding: utf-8 -*-
"""Does an earlier feedback token affect a later event readout? 3-step random
episodes; target = event at step 2; input includes observations/actions and
(two) previous feedback tokens, but NOT the target feedback token. Compare
with_prev vs no_prev. No manual labels; no slow loop; not L1/paper."""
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
from field_trajectory_event_v1 import EVENT_CODES
from field_event_readout_v0 import EventFieldModel, CLASSES

D = 64


def build_episode(seed, rules, cb, with_prev):
    rng = np.random.default_rng(seed)
    env = RealRuleFieldV0(seed=seed)
    obs, _ = env.reset()
    fld = UnifiedTokenField()
    last_ev = None
    for t in range(3):
        for c in cb.encode(image_patches(obs, patch=4)):
            fld.append("image", "vq_patch", int(c))
        a = int(rng.integers(5))
        fld.append("text", "action_control", a)
        obs, _, _, info = env.step(a)
        ev = info["event"]
        if t < 2:
            if with_prev:
                fld.append("text", "feedback_control", EVENT_CODES.get(ev, 25))
        else:
            last_ev = ev
    for r in rules:
        for s in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    return fld, last_ev


def train_eval(fields, labels, name):
    torch.manual_seed(6)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    lab = torch.tensor([CLASSES.index(e) for e in labels], dtype=torch.long)
    perm = torch.randperm(240)
    tr, te = perm[:200], perm[200:]
    model = EventFieldModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        model.train()
        for i in range(0, 200, 16):
            idx = tr[i:i + 16]
            loss = F.cross_entropy(model(ids[idx], mids[idx]), lab[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(ids[te], mids[te]).argmax(-1)
        acc = float((pred == lab[te]).float().mean())
    return {"name": name, "field_tokens": len(fields[0].tokens),
            "test_accuracy": acc}


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    out = {"note": "previous-feedback conditioning; target=step-2 event; target feedback token absent; "
                   "no manual labels; no slow loop; not L1/paper", "results": {}}
    for with_prev in (True, False):
        fields = []; labels = []
        for i in range(240):
            f, ev = build_episode(20261400 + i, rules, cb, with_prev)
            fields.append(f); labels.append(ev)
        out["results"]["with_prev" if with_prev else "no_prev"] = train_eval(
            fields, labels, "with_prev" if with_prev else "no_prev")
        out.setdefault("events_step2", {
            "with_prev": {c: int(sum(1 for e in labels if e == c)) for c in CLASSES},
        })
        if not with_prev:
            out["events_step2"]["no_prev"] = out["events_step2"]["with_prev"]
    open(os.path.join(HERE, "field_feedback_prev_event_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
