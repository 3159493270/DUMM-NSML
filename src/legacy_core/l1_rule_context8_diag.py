# -*- coding: utf-8 -*-
"""l1_rule_context8_diag.py: non-oracle rule induction with 8 examples per field (easier),
same-param context Transformer sees examples+query. Diagnostic only; NOT L1 full.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_rule_induction_diag import V16

HERE = os.path.dirname(os.path.abspath(__file__))
NEX = 8


def gen_task(g):
    k = int(torch.randint(1, 16, (1,), generator=g).item())
    xs = torch.randperm(V16, generator=g)[:NEX + 1].tolist()
    ex = xs[:NEX]; q = int(xs[NEX])
    field = []
    for x in ex: field += [int(x), int((x + k) % 16)]
    return field + [q], int((q + k) % 16)


def batch(g, n=16):
    xs, ys = [], []
    for _ in range(n):
        x, y = gen_task(g); xs.append(x); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main():
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    model = MatchedBaseline(); opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    t0 = time.time(); steps = 2000
    for step in range(steps):
        x, y = batch(g); model.train()
        lg = model(x, None)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    ge = torch.Generator().manual_seed(20261251 + 777)
    xs, ys = [], []
    for _ in range(256):
        x, y = gen_task(ge); xs.append(x); ys.append(y)
    x = torch.tensor(xs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        acc = float((model(x, None)[:, -1, :].argmax(-1) == y).float().mean())
    out = {"note": "non-oracle rule induction with 8 examples; context Transformer; NOT L1 result", "steps": steps,
           "batch": 16, "examples": NEX, "params": sum(p.numel() for p in model.parameters()),
           "elapsed_s": round(time.time() - t0, 1), "context_transformer_acc": round(acc, 4), "chance": .0625, "n": 256}
    open(os.path.join(HERE, "l1_rule_context8_diag_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
