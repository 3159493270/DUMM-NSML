# -*- coding: utf-8 -*-
"""Slow-state ΔW: start from train Hebbian slow matrix, learn a low-rank
residual ΔW=U V^T by supervised contrastive replay on train z; evaluate kNN
retrieval on balanced OOD. State slow=S=slow0+ΔW, state_dict roundtrip.
Two-head shared field; no L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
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
R = 64


def main():
    SEED = int(os.environ.get("SLOW_SEED", "37"))
    torch.manual_seed(SEED)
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
        mem.prune(0.005)
        slow0 = mem.slow.clone()
        labels = torch.tensor([BASES.index(ev.replace("+fall", "")) for _, _, ev in tr_scenes], dtype=torch.long)
        # supervised contrastive on event labels (10 class) for train retrieval
        ev_labels = torch.tensor([EVENTS.index(ev) for _, _, ev in tr_scenes], dtype=torch.long)
        U = nn.Parameter(torch.randn(D, R) * 0.01)
        V = nn.Parameter(torch.randn(D, R) * 0.01)
        opt2 = torch.optim.Adam([U, V], lr=1e-2)
        for epoch in range(30):
            with torch.enable_grad():
                S = slow0 + U @ V.T
                u = F.normalize(ztr @ S, dim=1)
                logits = u @ u.T / 0.1
                logits = logits - logits.max(dim=1, keepdim=True).values
                logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
                mask = (ev_labels[:, None] == ev_labels[None, :]).float()
                mask.fill_diagonal_(0)
                denom = mask.sum(1).clamp_min(1)
                loss = -(logp * mask).sum(1).div(denom).mean()
                opt2.zero_grad(); loss.backward(); opt2.step()
        S = (slow0 + U @ V.T).detach()
        raw = knn(zte, ztr, [e for _, _, e in tr_scenes], [e for _, _, e in te_scenes])
        slow = knn(zte @ slow0, ztr @ slow0, [e for _, _, e in tr_scenes], [e for _, _, e in te_scenes])
        delta = knn(zte @ S, ztr @ S, [e for _, _, e in tr_scenes], [e for _, _, e in te_scenes])
        prune_res = {}
        for q in [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]:
            Sp = S.clone()
            if q > 0:
                thr = torch.quantile(Sp.abs().flatten(), q)
                Sp[Sp.abs() < thr] = 0.0
            prune_res[str(q)] = {
                "sparsity": float((Sp == 0).float().mean()),
                "knn_event": knn(zte @ Sp, ztr @ Sp, [e for _, _, e in tr_scenes], [e for _, _, e in te_scenes]),
            }
        sv, rank = svd_rank(S)
        stable = stable_rank(S)
    mem.slow = S
    tag = "" if SEED == 37 else f"_seed{SEED}"
    sd_path = os.path.join(HERE, f"field_slow_delta_prune_v0{tag}.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = OnlineReplayState(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = all(bool(torch.equal(mem.state_dict()[k], mem2.state_dict()[k])) for k in mem.state_dict())
    res = {
        "note": "slow ΔW=U V^T trained by supervised contrastive replay; S=Hebbian slow+ΔW; "
                "kNN event retrieval raw vs slow0 vs ΔW; no L1/paper",
        "knn_event_raw": raw, "knn_event_slow0": slow, "knn_event_delta": delta,
        "slow0_effective_rank": float(svd_rank(slow0)[1]), "slow0_stable_rank": float(stable_rank(slow0)),
        "delta_effective_rank": rank, "delta_stable_rank": stable,
        "delta_top5": sv, "rank_R": R,
        "prune": prune_res,
        "state_dict_roundtrip_exact": exact,
        "state_dict_keys": sorted(mem.state_dict().keys()),
        "train_supervised_contrastive_loss_final": float(loss),
    }
    open(os.path.join(HERE, f"field_slow_delta_prune_v0{tag}_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


def knn(q, k, labels, y):
    scores = q @ k.T
    idx = scores.argmax(1).tolist()
    pred = [labels[i] for i in idx]
    return float(np.mean([a == b for a, b in zip(pred, y)]))


if __name__ == "__main__":
    main()
