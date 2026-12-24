# -*- coding: utf-8 -*-
"""Fix EMA alpha=0.05 and check stability: repeated state construction from
the same hierarchical vectors, replay, prune, state_dict save/load exactly.
Same 480 train / 240 OOD seed-32 model; no slow training; not L1/paper."""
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
from field_hier_slow_ema_v0 import EmaOnlineState
from field_contrastive_fastslow_v1 import svd_rank
from field_slow_centered_v0 import stable_rank

D = 64
ALPHA = 0.05


def build_state(z):
    mem = EmaOnlineState(D, alpha=ALPHA)
    buf = [mem.write(v) for v in z]
    mem.replay(buf, eta_slow=0.05)
    pruned = mem.prune(0.005)
    sv, rank = svd_rank(mem.slow)
    return mem, {"pruned": pruned, "slow_effective_rank": rank,
                 "slow_stable_rank": stable_rank(mem.slow), "slow_top5": sv,
                 "slow_norm": float(mem.slow.norm()), "slow_sparsity": float((mem.slow == 0).float().mean())}


def main():
    torch.manual_seed(31)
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
    mem1, stat1 = build_state(z)
    mem2, stat2 = build_state(z)
    same_rank = stat1["slow_effective_rank"] == stat2["slow_effective_rank"]
    same_norm = stat1["slow_norm"] == stat2["slow_norm"]
    mem3, _ = build_state(z)
    sd_path = os.path.join(HERE, "field_hier_slow_ema_stable_v0.pt")
    torch.save(mem3.state_dict(), sd_path)
    mem4 = EmaOnlineState(D, alpha=ALPHA)
    mem4.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = all(bool(torch.equal(mem3.state_dict()[k], mem4.state_dict()[k]))
                for k in mem3.state_dict())
    res = {
        "note": "fixed EMA alpha=0.05 state stability; 480 train / 240 OOD; "
                "no slow training; not L1/paper",
        "test_event_accuracy": event_acc, "alpha": ALPHA,
        "state_stat": stat1, "repeat_same_rank": same_rank,
        "repeat_same_slow_norm": same_norm,
        "state_dict_roundtrip_exact": exact,
        "state_dict_keys": sorted(mem4.state_dict().keys()),
    }
    open(os.path.join(HERE, "field_hier_slow_ema_stable_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
