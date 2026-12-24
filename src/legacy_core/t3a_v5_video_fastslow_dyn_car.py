# -*- coding: utf-8 -*-
"""t3a_v5_video_fastslow_dyn_car.py — video+gate+fast/slow + dynamic neuron bank.
One toy car with text+image+video+memory, fact write, read/gate, fast/slow
synapses and dyn_in/dyn_out/dyn_active. No slow replay/grow-prune; NOT formal.
v12 TRAIN; 3 seeds x 1500; not 6.8M.
"""
import json, math, os, random, time, torch
import torch.nn as nn
import torch.nn.functional as F
from t3a_v5_gated_fastslow_car import T3AGatedFastSlowCar
from t3a_v5_video_car import build_video_episode, eval_video, load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards, _sin_pe, N_TYPES, MEMORY_LO
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "t3a_v5_video_fastslow_dyn_car_results.json")
SEEDS = [20261251, 20261252, 20261253]
T2_SEEDS = [20261225, 20261226, 20261227]
H0 = 32


class T3AVideoFastSlowDynCar(T3AGatedFastSlowCar):
    def __init__(self):
        super().__init__()
        d = self.d
        self.dyn_in = nn.Parameter(torch.randn(H0, d) * 0.02)
        self.dyn_out = nn.Parameter(torch.randn(d, H0) * 0.02)
        self.register_buffer("dyn_active", torch.ones(H0, dtype=torch.bool))
        self.register_buffer("dyn_usage", torch.zeros(H0))

    def backbone_h(self, input_ids, type_ids, pos_ids=None, type_zero=False):
        L = input_ids.shape[0]; ids = input_ids.clamp(0, 524)
        x = self.embed(ids)
        if not type_zero:
            x = x + self.type_embed(type_ids.clamp(0, N_TYPES - 1))
        if pos_ids is None:
            pos_ids = torch.arange(L, dtype=torch.long, device=ids.device)
        x = x + _sin_pe(L, self.d, x.device)
        h, _ = self.gru(x[None]); h = h[0]
        pre = h @ self.dyn_in.t(); act = F.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        return h + act @ self.dyn_out.t()


def main():
    t0 = time.time(); torch.set_num_threads(6)
    cards = load_v12_train_cards(); vs, vsha = load_video_cards(); cards["video_cards"] = vs
    res = {"note": "T3a v5 toy: text+image+video+memory; write+read+gate+fast/slow+dyn bank; no replay/grow; v12 TRAIN; 3 seeds x 1500; NOT formal T3a/T4",
           "video_cards_sha256": vsha, "runs": []}
    for seed, t2seed in zip(SEEDS, T2_SEEDS):
        torch.manual_seed(t2seed); random.seed(t2seed)
        t2m, t2ev = train_seed(t2seed, 1000, 4, verbose=False)
        kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
        vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
        vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
        torch.manual_seed(seed); random.seed(seed)
        model = T3AVideoFastSlowDynCar()
        model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
        model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
        params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
        for step in range(1, 1501):
            ph = ("A", "B", "C")[(step - 1) % 3]
            ep = build_video_episode(cards, (step // 3 + seed) % 200, ph, seed)
            out = model.run(ep)
            loss = out["query_loss"] + 1.0 * out["write_loss"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        accs = {ph: eval_video(model, cards, seed, ph, 10) for ph in ("A", "B", "C")}
        res["runs"].append({"seed": seed, "t2_seed": t2seed, "params": params,
                            "acc": {ph: accs[ph][0] for ph in accs},
                            "key_acc": {ph: accs[ph][1] for ph in accs},
                            "value_acc": {ph: accs[ph][2] for ph in accs},
                            "dyn_active_n": int(model.dyn_active.sum()),
                            "dyn_in_state_dict": "dyn_in" in model.state_dict(),
                            "fast_in_state_dict": "fast" in model.state_dict(),
                            "slow_in_state_dict": "slow" in model.state_dict(),
                            "fast_norm": round(float(model.fast.norm()), 3),
                            "slow_norm": round(float(model.slow.norm()), 3),
                            "t2_model_write": t2ev["accuracy"]["model_write"]})
        print("SEED", seed, "acc", {ph: accs[ph][0] for ph in accs},
              "key", {ph: accs[ph][1] for ph in accs},
              "val", {ph: accs[ph][2] for ph in accs}, flush=True)
    res["mean_acc"] = {ph: round(sum(r["acc"][ph] for r in res["runs"]) / len(res["runs"]), 4) for ph in ("A", "B", "C")}
    res["elapsed_s"] = round(time.time() - t0, 1)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"mean_acc": res["mean_acc"], "elapsed_s": res["elapsed_s"], "params": res["runs"][0]["params"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
