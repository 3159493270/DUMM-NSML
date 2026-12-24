# -*- coding: utf-8 -*-
"""T2c diagnostic: 1 seed x 300 steps; print query_before / query_after / rewrite."""
import json, random, time, torch
from t3a_v5_rewrite_car import T3ARewriteCar
from t3a_v5_video_car import build_video_episode, load_video_cards
from t3a_shared_field_pilot import load_v12_train_cards
from t2a_write_head_pilot import train_seed, VAL_LO, VAL_N

cards = load_v12_train_cards(); vs, _ = load_video_cards(); cards["video_cards"] = vs
torch.set_num_threads(6); torch.manual_seed(20261225); random.seed(20261225)
t2m, _ = train_seed(20261225, 1000, 4, verbose=False)
kw = t2m.write_head.weight[:128].detach().clone(); kb = t2m.write_head.bias[:128].detach().clone()
vw = t2m.write_head.weight[VAL_LO:VAL_LO + VAL_N].detach().clone()
vb = t2m.write_head.bias[VAL_LO:VAL_LO + VAL_N].detach().clone()
torch.manual_seed(20261251); random.seed(20261251)
model = T3ARewriteCar(); model.key_head.weight.data.copy_(kw); model.key_head.bias.data.copy_(kb)
model.value_head.weight.data.copy_(vw); model.value_head.bias.data.copy_(vb)
opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=1e-3)
for step in range(1, 301):
    ph = ("A", "B", "C")[(step - 1) % 3]
    ep = build_video_episode(cards, (step // 3 + 20261251) % 200, ph, 20261251)
    out = model.run_rewrite(ep)
    loss = (out["query_after"] + 0.5 * out["rewrite_loss"] + 0.2 * out["query_before"]
            + 0.5 * out["key_loss"] + 0.5 * out["value_loss"])
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step in (1, 50, 100, 200, 300):
        print(step, "q_before", round(out["query_before"].item(), 3), "q_after", round(out["query_after"].item(), 3),
              "before_acc", round(out["query_before_acc"], 3), "after_acc", round(out["query_after_acc"], 3),
              "rw", out["rewrite_correct"], "key", round(out["key_acc"], 3), "val", round(out["value_acc"], 3), flush=True)

model.eval()
with torch.no_grad():
    ep = build_video_episode(cards, 200, "A", 20261251)
    for name, kw in (("model", {}), ("force_true", {"force_true": True}), ("no_rewrite", {"no_rewrite": True})):
        o = model.run_rewrite(ep, **kw)
        print("TEST", name, "before_acc", round(o["query_before_acc"], 3), "after_acc", round(o["query_after_acc"], 3),
              "rw", o["rewrite_correct"], "key", round(o["key_acc"], 3), "val", round(o["value_acc"], 3), flush=True)
