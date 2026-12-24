# -*- coding: utf-8 -*-
"""Raw vs centered vs PCA-whitened hierarchical action vectors written to
OnlineReplayState (causal whiten + fast/slow), replay, prune. Balanced
curriculum 480 / OOD 240; no slow training; not L1/paper."""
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
from field_hier_slow_centered_v0 import run_state

D = 64


def main():
    torch.manual_seed(28)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    tr_scenes, _ = make_data(48, 20265001)
    rng = np.random.default_rng(20269000)
    ood_scenes = []
    for ev in EVENTS:
        for _ in range(24):
            o, a, actual = scene_bal(ev, rng)
            ood_scenes.append((o, a, actual))
    tr_ids, tr_mids, tr_act, tr_base, tr_fall, _ = build(tr_scenes, rules, cb)
    te_ids, te_mids, te_act, te_base, te_fall, te_ev = build(ood_scenes, rules, cb)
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
        combined = [["moved", "blocked", "blocked_heavy", "pushed", "no_block"][int(b)] +
                    ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
        event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
        h = model.field.encode(tr_ids, tr_mids)
        w = torch.softmax(model.attn(h), dim=1)
        z = (h * w).sum(dim=1)
    zc = F.normalize(z - z.mean(0, keepdim=True), dim=-1)
    cov = zc.T @ zc / (len(zc) - 1) if False else (z - z.mean(0, keepdim=True)).T @ (z - z.mean(0, keepdim=True)) / (len(z) - 1)
    evals, evecs = torch.linalg.eigh(cov)
    W = evecs @ torch.diag(1.0 / torch.sqrt(evals.clamp_min(1e-5))) @ evecs.T
    zw = F.normalize((z - z.mean(0, keepdim=True)) @ W, dim=-1)
    out = {"note": "raw/centered/whitened hierarchical vectors -> OnlineReplayState; no slow training; not L1/paper",
           "test_event_accuracy": event_acc, "n_train": len(tr_scenes),
           "raw": run_state(z, "raw"), "centered": run_state(zc, "centered"),
           "whitened": run_state(zw, "whitened")}
    open(os.path.join(HERE, "field_hier_slow_whiten_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
