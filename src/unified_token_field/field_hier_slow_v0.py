# -*- coding: utf-8 -*-
"""Hierarchical action model's attention-pooled field vectors -> OnlineState
(causal mean/m2/n + fast/slow) -> replay buffer -> slow update -> long prune.
Train on balanced curriculum 480, test on balanced 3-5 OOD 240; no new training
after OOD; no audio/video; not L1/paper."""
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
from field_online_state_v0 import OnlineState
from field_contrastive_fastslow_v1 import svd_rank
from field_slow_centered_v0 import stable_rank

D = 64


class OnlineReplayState(OnlineState):
    def replay(self, vectors_w, eta_slow=0.05):
        with torch.no_grad():
            for w in vectors_w:
                outer = torch.outer(w.reshape(-1), w.reshape(-1))
                self.slow.mul_(1.0 - eta_slow).add_(outer, alpha=eta_slow)


def main():
    torch.manual_seed(23)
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
        base_acc = float((pb == te_base).float().mean())
        fall_acc = float((pf == te_fall).float().mean())
        combined = [["moved", "blocked", "blocked_heavy", "pushed", "no_block"][int(b)] +
                    ("+fall" if int(f) else "") for b, f in zip(pb.tolist(), pf.tolist())]
        event_acc = float(np.mean([a == b for a, b in zip(combined, te_ev)]))
        # pooled train field vectors
        h = model.field.encode(tr_ids, tr_mids)
        w = torch.softmax(model.attn(h), dim=1)
        z = (h * w).sum(dim=1)
    mem = OnlineReplayState(D)
    buf = []
    for v in z:
        buf.append(mem.write(v))
    mem.replay(buf, eta_slow=0.05)
    pruned = mem.prune(0.005)
    sv, rank = svd_rank(mem.slow)
    sd_path = os.path.join(HERE, "field_hier_slow_v0.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = OnlineReplayState(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = all(bool(torch.equal(mem.state_dict()[k], mem2.state_dict()[k]))
                for k in mem.state_dict())
    res = {
        "note": "hierarchical action model pooled vectors -> online causal state + replay + prune; "
                "trained on curriculum 480; tested on balanced OOD 240; no slow training; not L1/paper",
        "test_base_accuracy": base_acc, "test_fall_accuracy": fall_acc,
        "test_combined_event_accuracy": event_acc,
        "n_train_fields": len(tr_scenes), "n_ood": len(ood_scenes),
        "state_dict_keys": sorted(mem.state_dict().keys()),
        "fast_norm": float(mem.fast.norm()), "slow_norm": float(mem.slow.norm()),
        "slow_effective_rank": rank, "slow_stable_rank": stable_rank(mem.slow),
        "slow_top5": sv,
        "pruned_slow_entries": pruned,
        "slow_sparsity": float((mem.slow == 0).float().mean()),
        "state_dict_roundtrip_exact": exact,
    }
    open(os.path.join(HERE, "field_hier_slow_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
