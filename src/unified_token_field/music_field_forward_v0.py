# -*- coding: utf-8 -*-
"""Music native-token entry smoke: load real music_cards VQ tokens into ONE
UnifiedTokenField (audio modality) + shared FieldModel forward/backward/state.
No rule learning, no training, no token-vocab task claims."""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, MODALITIES
from field_model import FieldModel

CARDS = os.path.join(os.path.dirname(HERE), "教材", "扩展", "v12", "music_cards.json")


def main():
    cards = json.load(open(CARDS, encoding="utf-8"))["cards"]
    tok = cards[0]["tokens"]
    fld = UnifiedTokenField()
    for c in tok:
        fld.append("audio", "music_vq", int(c) % 256)
    fld.assert_unified()
    path = os.path.join(HERE, "music_field_forward_v0_field.json")
    fld.save(path)
    loaded = UnifiedTokenField.load(path)
    loaded.assert_unified()
    ids, mids = fld.to_tensors()
    torch.manual_seed(31)
    model = FieldModel(vocab_size=1792, num_modalities=len(MODALITIES), d=64)
    out = model(ids, mids)
    loss = out.mean()
    loss.backward()
    finite = bool(torch.isfinite(out).all() and torch.isfinite(loss))
    grads = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    res = {
        "note": "music native VQ token entry smoke in one UnifiedTokenField; no rule learning/training; not L1/相元",
        "cards_total": len(cards),
        "card_id": cards[0].get("id"), "source": cards[0].get("source"),
        "music_tokens": len(tok), "token_min": min(tok), "token_max": max(tok),
        "field_tokens": len(fld.tokens), "single_field": True,
        "modalities_present": sorted(set(t.modality for t in fld.tokens)),
        "reload_exact": len(loaded.tokens) == len(fld.tokens),
        "forward_finite": finite, "all_grads_finite": grads,
        "params": sum(p.numel() for p in model.parameters()),
        "saved_field": "music_field_forward_v0_field.json",
        "boundary": "music native token can enter field; music rules not modeled/learned; not 相元",
    }
    open(os.path.join(HERE, "music_field_forward_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
