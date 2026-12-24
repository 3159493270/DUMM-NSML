# -*- coding: utf-8 -*-
"""Multi-head pooled vectors (K=4, diversity λ=0.2) are orthogonalized per
field (Gram-Schmidt) before writing into OnlineReplayState + replay + prune;
check event accuracy and slow rank. No slow training; not L1/paper."""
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
from field_event_hier_action_v0 import build
from field_event_multipool_v0 import MultiPoolActionModel
from field_hier_slow_v0 import OnlineReplayState
from field_contrastive_fastslow_v1 import svd_rank
from field_slow_centered_v0 import stable_rank

D = 64
K = 4


def orth_rows(z):
    basis = []; out = []
    for v in z:
        w = v.clone()
        for b in basis:
            w = w - torch.dot(w, b) * b
        n = float(w.norm())
        if n > 1e-6:
            basis.append(w / n)
            out.append(w)
        else:
            out.append(torch.zeros_like(w))
    return torch.stack(out)


def main():
    torch.manual_seed(27)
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
    tr_ids, tr_mids, tr_act, tr_base, tr_fall, _ = build(tr_scenes, rules, cb)
    te_ids, te_mids, te_act, te_base, te_fall, te_ev = build(te_scenes, rules, cb)
    model = MultiPoolActionModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    eye = torch.eye(K)
    for epoch in range(30):
        model.train()
        for i in range(0, len(tr_ids), 16):
            b = slice(i, i + 16)
            lb, lf = model(tr_ids[b], tr_mids[b], tr_act[b])
            z = model.pool(tr_ids[b], tr_mids[b])
            zn = F.normalize(z, dim=-1)
            sim = torch.einsum("bkd,bjd->bkj", zn, zn)
            div = ((sim - eye.unsqueeze(0)) ** 2).mean()
            loss = (F.cross_entropy(lb, tr_base[b]) + F.cross_entropy(lf, tr_fall[b])
                    + 0.2 * div)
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
        ztr = model.pool(tr_ids, tr_mids)  # [N,K,D]
        zorth = torch.stack([orth_rows(z) for z in ztr])  # [N,K,D]
        zn = F.normalize(ztr, dim=-1)
        sim = torch.einsum("nkd,njd->nkj", zn, zn)
        off = sim[:, ~torch.eye(K, dtype=torch.bool)]
        head_cos = float(off.mean())
        mem = OnlineReplayState(D)
        buf = [mem.write(v) for v in zorth.reshape(-1, D)]
        mem.replay(buf, eta_slow=0.05)
        pruned = mem.prune(0.005)
        sv, rank = svd_rank(mem.slow)
        stable = stable_rank(mem.slow)
    res = {
        "note": "K=4 multi-head vectors orthogonalized per field before OnlineReplayState + replay + prune; "
                "balanced curriculum 480 / balanced OOD 240; no slow training; not L1/paper",
        "K": K, "test_base_accuracy": base_acc, "test_fall_accuracy": fall_acc,
        "test_combined_event_accuracy": event_acc,
        "head_pairwise_cosine_pre_orth": head_cos,
        "slow_effective_rank": rank, "slow_stable_rank": stable,
        "slow_top5": sv, "pruned": pruned,
        "slow_sparsity": float((mem.slow == 0).float().mean()),
    }
    open(os.path.join(HERE, "field_multipool_ortho_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
