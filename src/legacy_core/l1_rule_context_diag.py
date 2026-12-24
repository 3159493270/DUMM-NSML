# -*- coding: utf-8 -*-
"""l1_rule_context_diag.py: is the non-oracle token-rule task learnable by a same-param
Transformer that sees examples+query directly? Diagnostic only; NOT L1 full.
Input = field pairs + [query] (9 tokens); target = next token after query.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_rule_induction_diag import gen_task

HERE = os.path.dirname(os.path.abspath(__file__))


def batch(g, n=16):
    xs, ys = [], []
    for _ in range(n):
        q, field, y = gen_task(g)
        xs.append(field + q); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    model = MatchedBaseline(); opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    t0 = time.time(); steps = 10000
    for step in range(steps):
        x, y = batch(g)
        model.train()
        lg = model(x, None)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    ge = torch.Generator().manual_seed(20261251 + 777)
    xs, ys = [], []
    for _ in range(256):
        x, y = batch(ge, 1); xs.append(x[0].tolist()); ys.append(int(y[0]))
    x = torch.tensor(xs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        acc = float((model(x, None)[:, -1, :].argmax(-1) == y).float().mean())
    out = {"note": "non-oracle token-rule context Transformer diagnostic (same params); NOT L1 result",
           "steps": steps, "batch": 16, "params": sum(p.numel() for p in model.parameters()),
           "elapsed_s": round(time.time() - t0, 1), "context_transformer_acc": round(acc, 4), "chance": .0625, "n": 256}
    open(os.path.join(HERE, "l1_rule_context10000_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
