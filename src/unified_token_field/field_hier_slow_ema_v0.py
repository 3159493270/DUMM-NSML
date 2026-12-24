# -*- coding: utf-8 -*-
"""Online EMA covariance whitening for hierarchical action field vectors:
use only past stats to whiten current vector, then update mean/cov with EMA;
write to fast/slow, replay, prune, state_dict. Compare cumulative OnlineState
(raw result from field_hier_slow_v0). Balanced curriculum 480 / OOD 240; no
slow training; not L1/paper."""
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
from field_hier_slow_v0 import OnlineReplayState
from field_contrastive_fastslow_v1 import svd_rank
from field_slow_centered_v0 import stable_rank

D = 64
EPS = 1e-2
ALPHA = 0.05


class EmaOnlineState(OnlineReplayState):
    def __init__(self, d=D, alpha=ALPHA):
        super().__init__(d)
        self.alpha = alpha
        self.register_buffer("cov", torch.eye(d) * EPS)
        self.register_buffer("ema_n", torch.zeros(()))

    def whiten(self, x):
        eye = torch.eye(x.numel())
        evals, evecs = torch.linalg.eigh(self.cov + EPS * eye)
        W = evecs @ torch.diag(1.0 / torch.sqrt(evals.clamp_min(EPS))) @ evecs.T
        return F.normalize((x - self.mean) @ W, dim=-1)

    def write(self, x, eta_fast=0.2, eta_slow=0.02):
        x = x.detach().float().reshape(-1)
        w = self.whiten(x)
        outer = torch.outer(w, w)
        with torch.no_grad():
            self.fast.mul_(1.0 - eta_fast).add_(outer, alpha=eta_fast)
            self.slow.mul_(1.0 - eta_slow).add_(outer, alpha=eta_slow)
            delta = x - self.mean
            self.mean.add_(self.alpha * delta)
            self.cov.mul_(1.0 - self.alpha).add_(torch.outer(delta, delta), alpha=self.alpha)
            self.n.add_(1.0)
            self.ema_n.add_(1.0)
        return w


def main():
    torch.manual_seed(29)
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
    out = {"note": "online EMA covariance whitening (alpha=0.05) for hierarchical vectors; "
                   "balanced curriculum 480 / OOD 240; no slow training; not L1/paper",
           "test_event_accuracy": event_acc, "alpha": ALPHA, "eps": EPS, "n_train": 480}
    for name, mem in (("ema", EmaOnlineState(D)), ("cumulative", OnlineReplayState(D))):
        buf = [mem.write(v) for v in z]
        mem.replay(buf, eta_slow=0.05)
        pruned = mem.prune(0.005)
        sv, rank = svd_rank(mem.slow)
        out[name] = {"fast_norm": float(mem.fast.norm()), "slow_norm": float(mem.slow.norm()),
                     "slow_effective_rank": rank, "slow_stable_rank": stable_rank(mem.slow),
                     "slow_top5": sv, "pruned": pruned,
                     "slow_sparsity": float((mem.slow == 0).float().mean()),
                     "state_keys": sorted(mem.state_dict().keys())}
    open(os.path.join(HERE, "field_hier_slow_ema_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
