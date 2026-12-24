# -*- coding: utf-8 -*-
"""Event readout on NEW seeds of the same 8 scene families + online slow state
from the pooled attention vectors. Loads the trained event model; no new
training; no labels beyond world feedback; no slow replay; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_trajectory_event_v1 import scene, TARGETS
from field_event_readout_v0 import EventFieldModel, make_pre_field, CLASSES
from field_online_state_v0 import OnlineState
from field_contrastive_fastslow_v1 import svd_rank
from field_slow_centered_v0 import stable_rank

D = 64


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rng = np.random.default_rng(20262000)
    scenes = []
    for target in TARGETS:
        for _ in range(30):
            scenes.append(scene(target, rng))
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    labels = torch.tensor([CLASSES.index(ev) for _, _, ev in scenes], dtype=torch.long)
    model = EventFieldModel()
    model.load_state_dict(torch.load(os.path.join(HERE, "field_event_writeback_v0_model.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    with torch.no_grad():
        logits = model(ids, mids)
        pred = logits.argmax(-1)
        acc = float((pred == labels).float().mean())
        h = model.field.encode(ids, mids)
        w = torch.softmax(model.attn(h), dim=1)
        z = (h * w).sum(dim=1)
    mem = OnlineState(D)
    for v in z:
        mem.write(v)
    mem.prune(0.005)
    sv, rank = svd_rank(mem.slow)
    res = {
        "note": "new-seed event readout + online slow state from attention pools; "
                "model pretrained; no new training; no slow replay; not L1/paper",
        "n_scenes": 240, "field_tokens": len(fields[0].tokens),
        "new_seed_event_accuracy": acc,
        "slow_effective_rank": rank, "slow_stable_rank": stable_rank(mem.slow),
        "slow_top5": sv,
        "state_dict_keys": sorted(mem.state_dict().keys()),
        "n_written": float(mem.n),
    }
    open(os.path.join(HERE, "field_event_generalize_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
