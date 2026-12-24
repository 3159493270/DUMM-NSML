# -*- coding: utf-8 -*-
"""诊断：E1 单阶段 A 是否学得会（不是预注册实验）。"""
import os, sys, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from v35_dynamic_weight import TinyGPT, load_data, make_batch, eval_acc

for mode in ("full", "lora"):
    torch.manual_seed(0); trains, tests = load_data()
    m = TinyGPT(use_lora=(mode == "lora"))
    if mode == "lora":
        for p in m.parameters(): p.requires_grad = False
        params = m.lora_params()
        for p in params: p.requires_grad = True
    else: params = list(m.parameters())
    opt = torch.optim.Adam(params, lr=0.001); g = torch.Generator().manual_seed(1)
    for step in range(600):
        X, T, Y, pos = make_batch(trains, 32, g, "A")
        loss = F.cross_entropy(m(X, T)[torch.arange(len(X)), pos], Y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % 150 == 149: print(mode, step + 1, "loss", round(float(loss), 3), "A", round(eval_acc(m, tests, "A"), 3), flush=True)
    print(mode, "final A", round(eval_acc(m, tests, "A"), 3), flush=True)
