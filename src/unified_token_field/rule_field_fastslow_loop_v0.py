# -*- coding: utf-8 -*-
"""Fast/slow loop mechanism smoke: 3 online writes into fast/slow buffers,
slow replay of the replay buffer, delta = fast-slow, long-term prune of small
slow entries, state_dict save/load. Uses bridge-v2 field + random FieldModel;
NO training, NO labels; mechanism only, not learned atoms."""
import json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, MODALITY_IDS, VOCAB_SIZE
from field_model import FieldModel
from rule_field_fastslow_v0 import FastSlowMemory

D = 64


class LoopMemory(FastSlowMemory):
    def replay(self, vectors, eta_slow=0.05):
        with torch.no_grad():
            for v in vectors:
                outer = torch.outer(v.reshape(-1), v.reshape(-1))
                self.slow.mul_(1.0 - eta_slow).add_(outer, alpha=eta_slow)

    def prune(self, threshold=0.005):
        with torch.no_grad():
            mask = self.slow.abs() < threshold
            n = int(mask.sum().item())
            self.slow[mask] = 0.0
        return n

    def delta(self):
        return self.fast - self.slow


def main():
    fld = UnifiedTokenField.load(os.path.join(HERE, "rule_field_bridge_v2_state.json"))
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITY_IDS), d=D)
    model.load_state_dict(torch.load(os.path.join(HERE, "rule_field_bridge_v2_model.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()
    ids, mids = fld.to_tensors()
    with torch.no_grad():
        h = model.encode(ids, mids)
    x = h.mean(dim=1).squeeze(0)
    mem = LoopMemory(D)
    buffer = []
    for _ in range(3):
        mem.write(x)
        buffer.append(x.clone())
    fast_after = float(mem.fast.norm())
    slow_before_replay = float(mem.slow.norm())
    mem.replay(buffer, eta_slow=0.05)
    slow_after_replay = float(mem.slow.norm())
    delta_norm = float(mem.delta().norm())
    pruned = mem.prune(0.005)
    sparsity = float((mem.slow == 0).float().mean())
    sd_path = os.path.join(HERE, "rule_field_fastslow_loop_v0_state.pt")
    torch.save(mem.state_dict(), sd_path)
    mem2 = LoopMemory(D)
    mem2.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
    exact = bool(torch.equal(mem.fast, mem2.fast) and torch.equal(mem.slow, mem2.slow))
    res = {
        "note": "fast/slow loop mechanism smoke; 3 online writes + slow replay + long prune; "
                "no training; no labels; random FieldModel; not L1/paper",
        "field_tokens": len(fld.tokens),
        "online_writes": 3, "replay_samples": len(buffer),
        "fast_norm_after_online": fast_after,
        "slow_norm_before_replay": slow_before_replay,
        "slow_norm_after_replay": slow_after_replay,
        "delta_norm": delta_norm,
        "pruned_slow_entries": pruned,
        "slow_sparsity_after_prune": sparsity,
        "state_dict_keys": sorted(mem.state_dict().keys()),
        "state_dict_roundtrip_exact": exact,
    }
    open(os.path.join(HERE, "rule_field_fastslow_loop_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
