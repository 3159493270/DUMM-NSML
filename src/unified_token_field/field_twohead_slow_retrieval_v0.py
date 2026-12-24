# -*- coding: utf-8 -*-
"""Two-head shared field z -> OnlineReplayState (train memory) -> kNN event
retrieval with raw cosine vs slow-bilinear metric. Balanced curriculum 480 /
OOD 240; no slow training; not L1/paper."""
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
from field_event_readout_v0 import make_pre_field
from field_event_twohead_taskattn_v0 import TwoTaskAttn
from field_hier_slow_v0 import OnlineReplayState
from field_contrastive_fastslow_v1 import svd_rank
from field_slow_centered_v0 import stable_rank

D = 64
BASES = ["moved", "blocked", "blocked_heavy", "pushed", "no_block"]


def knn_acc(q, k, labels, y):
    scores = q @ k.T
    idx = scores.argmax(1)
    pred = [labels[i] for i in idx.tolist()]
    return float(np.mean([a == b for a, b in zip(pred, y)]))


def main():
    torch.manual_seed(36)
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
        htr = model.field.encode(tr_ids, tr_mids)
        hte = model.field.encode(te_ids, te_mids)
        ztr = (model._pool(htr, model.attn_base) + model._pool(htr, model.attn_fall)) / 2
        zte = (model._pool(hte, model.attn_base) + model._pool(hte, model.attn_fall)) / 2
        mem = OnlineReplayState(D)
        buf = [mem.write(v) for v in ztr]
        mem.replay(buf, eta_slow=0.05)
        pruned = mem.prune(0.005)
        sv, rank = svd_rank(mem.slow)
        stable = stable_rank(mem.slow)
        raw = knn_acc(zte, ztr, [e for _, _, e in tr_scenes], [e for _, _, e in te_scenes])
        s = zte @ mem.slow
        slow = knn_acc(s, ztr, [e for _, _, e in tr_scenes], [e for _, _, e in te_scenes])
        # per-group retrieval on base/fall (keys restricted to same fall status)
        labels = [e for _, _, e in tr_scenes]
        y = [e for _, _, e in te_scenes]
        base_raw = knn_acc(zte, ztr, [lv.replace("+fall", "") for lv in labels],
                           [lv.replace("+fall", "") for lv in y])
        base_slow = knn_acc(s, ztr, [lv.replace("+fall", "") for lv in labels],
                            [lv.replace("+fall", "") for lv in y])
        fall_raw = knn_acc(zte, ztr, [1 if lv.endswith("+fall") else 0 for lv in labels],
                           [1 if lv.endswith("+fall") else 0 for lv in y])
        fall_slow = knn_acc(s, ztr, [1 if lv.endswith("+fall") else 0 for lv in labels],
                            [1 if lv.endswith("+fall") else 0 for lv in y])
    res = {
        "note": "two-head shared field z, train OnlineReplayState, kNN retrieval raw vs slow-bilinear; "
                "curriculum 480 / OOD 240; no slow training; not L1/paper",
        "knn_event_raw": raw, "knn_event_slow": slow,
        "knn_base_raw": base_raw, "knn_base_slow": base_slow,
        "knn_fall_raw": fall_raw, "knn_fall_slow": fall_slow,
        "slow_effective_rank": rank, "slow_stable_rank": stable,
        "slow_top5": sv, "pruned": pruned,
        "slow_sparsity": float((mem.slow == 0).float().mean()),
    }
    open(os.path.join(HERE, "field_twohead_slow_retrieval_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
