# -*- coding: utf-8 -*-
"""Two-head shared field: test whether high-confidence predicted event tokens
written back into the field change the next readout. Balanced curriculum 480 /
OOD 240; no slow loop; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import OFFSET
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_event_curriculum_v1 import make_data
from field_event_ood_v1 import EVENTS, EVENT_CODES
from field_event_ood_balanced_v0 import scene_bal
from field_event_readout_v0 import make_pre_field
from field_event_twohead_taskattn_v0 import TwoTaskAttn

D = 64
BASES = ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]


def main():
    torch.manual_seed(33)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    tr_scenes, _ = make_data(48, 20265001)
    rng = np.random.default_rng(20269000)
    te_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rng)
            te_scenes.append((o, a, actual))
    tr_fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
                 for o, a, _ in tr_scenes]
    te_fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
                 for o, a, _ in te_scenes]
    tr_act = F.one_hot(torch.tensor([a for _, a, _ in tr_scenes], dtype=torch.long), 5).float()
    te_act = F.one_hot(torch.tensor([a for _, a, _ in te_scenes], dtype=torch.long), 5).float()
    tr_base = torch.tensor([BASES.index(ev.replace("+fall", "")) for _, _, ev in tr_scenes], dtype=torch.long)
    tr_fall = torch.tensor([1 if ev.endswith("+fall") else 0 for _, _, ev in tr_scenes], dtype=torch.long)
    te_base = torch.tensor([BASES.index(ev.replace("+fall", "")) for _, _, ev in te_scenes], dtype=torch.long)
    te_fall = torch.tensor([1 if ev.endswith("+fall") else 0 for _, _, ev in te_scenes], dtype=torch.long)
    tr_ids = torch.cat([f.to_tensors()[0] for f in tr_fields], 0)
    tr_mids = torch.cat([f.to_tensors()[1] for f in tr_fields], 0)
    te_ids = torch.cat([f.to_tensors()[0] for f in te_fields], 0)
    te_mids = torch.cat([f.to_tensors()[1] for f in te_fields], 0)
    model = TwoTaskAttn()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        model.train()
        for i in range(0, len(tr_ids), 16):
            b = slice(i, i + 16)
            lb, lf = model(tr_ids[b], tr_mids[b], tr_act[b])
            loss = F.cross_entropy(lb, tr_base[b]) + F.cross_entropy(lf, tr_fall[b])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        lb, lf = model(te_ids, te_mids, te_act)
        pbase = torch.softmax(lb, -1).max(-1).values
        pfall = torch.softmax(lf, -1).max(-1).values
        conf = pbase * pfall
        pb = lb.argmax(-1); pf = lf.argmax(-1)
        before = {
            "base": float((pb == te_base).float().mean()),
            "fall": float((pf == te_fall).float().mean()),
            "event": float(np.mean([(BASES[int(b)] + ("+fall" if int(f) else "")) == e
                                    for b, f, e in zip(pb.tolist(), pf.tolist(), [x[2] for x in te_scenes])])),
        }
        written = 0
        for i, f in enumerate(te_fields):
            if float(conf[i]) < 0.9:
                f.append("text", "pad", 0)
                continue
            ev = BASES[int(pb[i])] + ("+fall" if int(pf[i]) else "")
            f.append("text", "feedback_control", EVENT_CODES[ev])
            f.assert_unified()
            written += 1
    te_ids2 = torch.cat([f.to_tensors()[0] for f in te_fields], 0)
    te_mids2 = torch.cat([f.to_tensors()[1] for f in te_fields], 0)
    model.eval()
    with torch.no_grad():
        lb2, lf2 = model(te_ids2, te_mids2, te_act)
        pb2 = lb2.argmax(-1); pf2 = lf2.argmax(-1)
        after = {
            "base": float((pb2 == te_base).float().mean()),
            "fall": float((pf2 == te_fall).float().mean()),
            "event": float(np.mean([(BASES[int(b)] + ("+fall" if int(f) else "")) == e
                                    for b, f, e in zip(pb2.tolist(), pf2.tolist(), [x[2] for x in te_scenes])])),
        }
    res = {
        "note": "two-head shared field high-confidence predicted event token writeback; "
                "no slow loop; not L1/paper",
        "before": before, "after": after, "writeback_count": written,
        "threshold": 0.9, "test_n": len(te_scenes),
    }
    open(os.path.join(HERE, "field_twohead_writeback_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
