# -*- coding: utf-8 -*-
"""Fast/slow loop v1: three DIFFERENT raw observations from RealRuleField,
each encoded with the same full v2 field layout (120 image patch tokens via
data-fit k-means + 56 candidate rule symbols = 176 tokens), then 3 online
fast/slow writes, replay, long prune, state_dict roundtrip.
Random FieldModel, k-means codebook; no training; no labels; not L1/paper."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from rule_field_bridge_v1 import encode_rule
from rule_field_bridge_v2 import collect_images
from rule_field_fastslow_loop_v0 import LoopMemory

D = 64


def make_field(obs, rules, cb):
    fld = UnifiedTokenField()
    for c in cb.encode(image_patches(obs, patch=4)):
        fld.append("image", "vq_patch", int(c))
    for r in rules:
        for s in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    return fld


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    imgs = collect_images(200)
    X = np.vstack([image_patches(im, patch=4) for im in imgs])
    cb = KMeansCodebook(k=16, seed=20260801).fit(X, iters=30)
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    model.load_state_dict(torch.load(os.path.join(HERE, "rule_field_bridge_v2_model.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()

    # three different observations (reset-only frames are identical; advance actions)
    obs_list = collect_images(3, seed=20260820)
    fields = [make_field(obs, rules, cb) for obs in obs_list]
    vecs = []
    with torch.no_grad():
        for fld in fields:
            ids, mids = fld.to_tensors()
            h = model.encode(ids, mids)
            vecs.append(h.mean(dim=1).squeeze(0))
    vecs = torch.stack(vecs)
    cos = F.cosine_similarity(vecs[:, None, :], vecs[None, :, :], dim=-1)
    pairs = [float(cos[0, 1]), float(cos[0, 2]), float(cos[1, 2])]

    mem = LoopMemory(D)
    buffer = []
    for v in vecs:
        mem.write(v)
        buffer.append(v.clone())
    fast_after = float(mem.fast.norm())
    slow_before_replay = float(mem.slow.norm())
    mem.replay(buffer, eta_slow=0.05)
    slow_after_replay = float(mem.slow.norm())
    delta_norm = float(mem.delta().norm())
    pruned = mem.prune(0.005)
    sparsity = float((mem.slow == 0).float().mean())
    sd_path = os.path.join(HERE, "rule_field_fastslow_loop_v1_state.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = LoopMemory(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = bool(torch.equal(mem.fast, mem2.fast) and torch.equal(mem.slow, mem2.slow))
    # save first field for roundtrip evidence
    fp = os.path.join(HERE, "rule_field_fastslow_loop_v1_field0.json")
    fields[0].save(fp)
    fld2 = UnifiedTokenField.load(fp); fld2.assert_unified()
    res = {
        "note": "fast/slow loop v1; 3 different real observations; same v2 field layout; "
                "random FieldModel; k-means image tokens; no training; no labels; not L1/paper",
        "field_tokens_per_obs": len(fields[0].tokens),
        "fields": len(fields),
        "kmeans": {"patch": 4, "k": 16, "mse": round(cb.mse(X), 5)},
        "pairwise_cosine": pairs,
        "online_writes": 3, "replay_samples": len(buffer),
        "fast_norm_after_online": fast_after,
        "slow_norm_before_replay": slow_before_replay,
        "slow_norm_after_replay": slow_after_replay,
        "delta_norm": delta_norm,
        "pruned_slow_entries": pruned,
        "slow_sparsity_after_prune": sparsity,
        "field0_roundtrip": fld2.to_state() == fields[0].to_state(),
        "state_dict_roundtrip_exact": exact,
    }
    open(os.path.join(HERE, "rule_field_fastslow_loop_v1_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
