# -*- coding: utf-8 -*-
"""High-confidence event readout -> write field attention vectors into the
OnlineReplayState slow memory (not append token). Check state change, replay,
prune, state_dict roundtrip. Two-head shared field; balanced curriculum 480 /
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


def main():
    torch.manual_seed(35)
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
        h = model.field.encode(te_ids, te_mids)
        lb, lf = model(te_ids, te_mids, te_act)
        pb = lb.argmax(-1); pf = lf.argmax(-1)
        pbase = torch.softmax(lb, -1).max(-1).values
        pfall = torch.softmax(lf, -1).max(-1).values
        conf = pbase * pfall
        zb = model._pool(h, model.attn_base)
        zf = model._pool(h, model.attn_fall)
        z = (zb + zf) / 2.0
        mem = OnlineReplayState(D)
        before = float(mem.slow.norm())
        buf = []
        written = 0
        for i in range(len(te_ids)):
            if float(conf[i]) < 0.9:
                continue
            buf.append(mem.write(z[i]))
            written += 1
        after_write = float(mem.slow.norm())
        mem.replay(buf, eta_slow=0.05)
        pruned = mem.prune(0.005)
        sv, rank = svd_rank(mem.slow)
        stable = stable_rank(mem.slow)
        sd_path = os.path.join(HERE, "field_twohead_writeback_slow_v0.pt")
        torch.save(mem.state_dict(), sd_path)
        mem2 = OnlineReplayState(D)
        mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
        exact = all(bool(torch.equal(mem.state_dict()[k], mem2.state_dict()[k]))
                    for k in mem.state_dict())
    res = {
        "note": "high-confidence event writeback into OnlineReplayState (not field token); "
                "no slow training; no OOD readout after writeback; not L1/paper",
        "test_base_accuracy": float((pb == te_base).float().mean()),
        "test_fall_accuracy": float((pf == te_fall).float().mean()),
        "test_combined_event_accuracy": float(np.mean([
            (BASES[int(b)] + ("+fall" if int(f) else "")) == e
            for b, f, e in zip(pb.tolist(), pf.tolist(), [x[2] for x in te_scenes])])),
        "writeback_threshold": 0.9, "writebacks": written,
        "slow_norm_before": before, "slow_norm_after_write": after_write,
        "slow_effective_rank": rank, "slow_stable_rank": stable,
        "slow_top5": sv, "pruned": pruned,
        "slow_sparsity": float((mem.slow == 0).float().mean()),
        "state_dict_roundtrip_exact": exact,
        "state_dict_keys": sorted(mem.state_dict().keys()),
    }
    open(os.path.join(HERE, "field_twohead_writeback_slow_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
