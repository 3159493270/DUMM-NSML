# -*- coding: utf-8 -*-
"""Event prediction v1 with COMPOSITE event space (base and base+fall) on
random 3-5 block scenes. Attention readout inside FieldModel; no feedback
token in input; no slow loop; candidate symbols not atoms; not L1/paper."""
import json, os, sys
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from field_contrastive_v1 import collect_obs
from field_event_readout_v0 import EventFieldModel, make_pre_field

D = 64
BASES = ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]
EVENTS = BASES + [b + "+fall" for b in BASES]
EVENT_CODES = {e: 20 + i for i, e in enumerate(EVENTS)}
CLASSES = sorted(EVENT_CODES)


def scene(rng):
    env = RealRuleFieldV0(seed=1)
    cells = [(r, c) for r in range(5) for c in range(5)]
    rng.shuffle(cells)
    n = int(rng.integers(3, 6))
    blocks = [{"pos": cells[i], "weight": "light" if rng.random() < 0.5 else "heavy"}
              for i in range(1, n + 1)]
    env.set_state(agent=cells[0], facing=int(rng.integers(4)), blocks=blocks)
    obs = env.obs()
    a = int(rng.integers(5))
    obs2, _, _, info = env.step(a)
    return obs, a, info["event"]


def main():
    torch.manual_seed(7)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rng = np.random.default_rng(20264000)
    scenes = [scene(rng) for _ in range(1200)]
    counts = Counter(ev for _, _, ev in scenes)
    unknown = [e for e in counts if e not in EVENT_CODES]
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    labels = torch.tensor([CLASSES.index(ev) if ev in CLASSES else -1 for _, _, ev in scenes],
                          dtype=torch.long)
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    perm = torch.randperm(1200)
    tr, te = perm[:900], perm[900:]
    model = EventFieldModel(ncls=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(30):
        model.train(); ep = []
        for i in range(0, 900, 16):
            idx = tr[i:i + 16]
            loss = F.cross_entropy(model(ids[idx], mids[idx]), labels[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            ep.append(float(loss.item()))
        losses.append(float(np.mean(ep)))
    model.eval()
    with torch.no_grad():
        pred = model(ids[te], mids[te]).argmax(-1)
        acc = float((pred == labels[te]).float().mean())
        loss_te = float(F.cross_entropy(model(ids[te], mids[te]), labels[te]).item())
    sd = os.path.join(HERE, "field_event_ood_v1.pt")
    torch.save(model.state_dict(), sd)
    res = {
        "note": "composite event space base/base+fall; random 3-5 block scenes; "
                "no feedback token in input; no slow loop; candidate symbols not atoms; not L1/paper",
        "n_scenes": 1200, "n_train": 900, "n_test": 300,
        "field_tokens": len(fields[0].tokens),
        "event_space": EVENTS, "event_counts": dict(counts),
        "unknown_events": unknown,
        "train_loss_by_epoch": losses,
        "test_event_loss": loss_te, "test_event_accuracy": acc,
        "model_params": sum(p.numel() for p in model.parameters()),
        "state_dict_saved": True,
    }
    open(os.path.join(HERE, "field_event_ood_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
