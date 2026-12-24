# -*- coding: utf-8 -*-
"""Fast/slow memory surface v0 over the bridge-v2 unified field (image tokens +
candidate rule symbols). One write updates fast and slow buffers; state_dict
save/load roundtrip. No training, no labels; not L1/paper. This is only a
dynamic-memory interface smoke, not learned atom/weights."""
import json, os, sys
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel

D = 64


class FastSlowMemory(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.register_buffer("fast", torch.zeros(d, d))
        self.register_buffer("slow", torch.zeros(d, d))

    def write(self, x, eta_fast=0.2, eta_slow=0.02):
        x = x.detach().float().reshape(-1)
        outer = torch.outer(x, x)
        with torch.no_grad():
            self.fast.mul_(1.0 - eta_fast).add_(outer, alpha=eta_fast)
            self.slow.mul_(1.0 - eta_slow).add_(outer, alpha=eta_slow)
        return outer


def main():
    fld = UnifiedTokenField.load(os.path.join(HERE, "rule_field_bridge_v2_state.json"))
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    model.load_state_dict(torch.load(os.path.join(HERE, "rule_field_bridge_v2_model.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()
    ids, mids = fld.to_tensors()
    with torch.no_grad():
        h = model.encode(ids, mids)  # [1, 176, 64]
    x = h.mean(dim=1).squeeze(0)
    mem = FastSlowMemory(D)
    before = {"fast": float(mem.fast.norm()), "slow": float(mem.slow.norm())}
    mem.write(x)
    after = {"fast": float(mem.fast.norm()), "slow": float(mem.slow.norm()),
             "fast_slow_diff": float((mem.fast - mem.slow).norm())}
    sd_path = os.path.join(HERE, "rule_field_fastslow_v0_state.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = FastSlowMemory(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = bool(torch.equal(mem.fast, mem2.fast) and torch.equal(mem.slow, mem2.slow))
    res = {
        "note": "fast/slow memory surface smoke; one write; no training; no labels; not L1/paper",
        "field_tokens": len(fld.tokens),
        "field_modalities": fld.summary()["by_modality"],
        "x_shape": list(x.shape),
        "before": before, "after": after,
        "state_dict_keys": sorted(mem.state_dict().keys()),
        "state_dict_roundtrip_exact": exact,
    }
    open(os.path.join(HERE, "rule_field_fastslow_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
