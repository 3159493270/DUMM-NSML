# -*- coding: utf-8 -*-
"""Bridge v2: raw RealRuleField image tokens + structured candidate-rule tokens
in ONE UnifiedTokenField (image + xiangyuan modalities), then FieldModel forward
and state_dict roundtrip. Image tokenizer: data-fit k-means patch codebook
(native_vq_tokenizer; grayscale 4x4 patches, k=16); not neural VQ, no labels.
Candidate symbols are unused xiangyuan codes, not validated atoms. No training."""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from native_vq_tokenizer import KMeansCodebook, image_patches
from real_rule_field_v0 import RealRuleFieldV0
from rule_field_bridge_v1 import encode_rule


def collect_images(n_frames=200, seed=20260750):
    rng = np.random.default_rng(seed)
    env = RealRuleFieldV0(seed=seed)
    imgs = []
    for ep in range(n_frames):
        obs, _ = env.reset()
        # a few random steps give different configurations
        for _ in range(int(rng.integers(0, 6))):
            obs, _, _, _ = env.step(int(rng.integers(5)))
        imgs.append(obs)
    return imgs


def main():
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    imgs = collect_images(200)
    X = np.vstack([image_patches(im, patch=4) for im in imgs])
    cb = KMeansCodebook(k=16, seed=20260750).fit(X, iters=30)
    # one raw observation -> image tokens
    obs, _ = RealRuleFieldV0(seed=20260751).reset()
    codes = cb.encode(image_patches(obs, patch=4))
    fld = UnifiedTokenField()
    for c in codes:
        fld.append("image", "vq_patch", int(c))
    for r in rules:
        for s in encode_rule(r):
            fld.append("xiangyuan", "candidate_symbol", s)
    fld.assert_unified()
    field_state = fld.to_state()
    field_path = os.path.join(HERE, "rule_field_bridge_v2_state.json")
    fld.save(field_path)
    fld2 = UnifiedTokenField.load(field_path); fld2.assert_unified()
    ids, mids = fld2.to_tensors()
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=64)
    model.eval()
    with torch.no_grad():
        out = model(ids, mids)
    sd_path = os.path.join(HERE, "rule_field_bridge_v2_model.pt")
    torch.save(model.state_dict(), sd_path)
    model2 = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=64)
    model2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    model2.eval()
    with torch.no_grad():
        out2 = model2(ids, mids)
    res = {
        "note": "bridge v2 smoke; k-means image patch tokens + structured candidate symbols in one field; "
                "not neural VQ; candidate codes are not atoms; no training; not L1/paper",
        "kmeans": {"patch": 4, "k": 16, "mse": round(cb.mse(X), 5), "n_patch_vectors": int(X.shape[0])},
        "image_tokens": int(len(codes)),
        "candidate_symbols": int(sum(len(encode_rule(r)) for r in rules)),
        "rules": len(rules),
        "field_tokens": len(fld2.tokens),
        "field_summary": fld2.summary(),
        "field_roundtrip": fld2.to_state() == field_state,
        "model": "FieldModel(vocab_size=1792, d=64)",
        "model_params": model.param_count(),
        "forward_shape": list(out.shape),
        "state_dict_roundtrip_exact": bool(torch.equal(out, out2)),
        "image_token_codes_head": [int(c) for c in codes[:10]],
    }
    open(os.path.join(HERE, "rule_field_bridge_v2_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
