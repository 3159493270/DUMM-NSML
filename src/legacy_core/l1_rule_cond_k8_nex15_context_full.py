# -*- coding: utf-8 -*-
"""l1_rule_cond_k8_nex15_context_full.py: 3-seed context Transformer control for
non-oracle conditional k8 rule with 15 examples. CPU only; prereg v1; NOT full L1/T3.
"""
import json, os, time, torch
import torch.nn.functional as F
from l1_fpr_text_matched import MatchedBaseline
from l1_rule_cond_k8_nex15_diag import gen_task

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [20261251, 20261252, 20261253]; STEPS = 2000


def batch(g, n=16):
    xs, ys = [], []
    for _ in range(n):
        x, y = gen_task(g); xs.append(x); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def one(seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    model = MatchedBaseline(); opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(STEPS):
        x, y = batch(g); model.train()
        lg = model(x, None)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    ge = torch.Generator().manual_seed(seed + 777)
    xs, ys = [], []
    for _ in range(256):
        x, y = gen_task(ge); xs.append(x); ys.append(y)
    x = torch.tensor(xs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        acc = float((model(x, None)[:, -1, :].argmax(-1) == y).float().mean())
    return {"seed": seed, "elapsed_s": round(time.time() - t0, 1), "params": sum(p.numel() for p in model.parameters()),
            "context_transformer_acc": round(acc, 4), "n": 256}


def main():
    out = {"note": "context Transformer 3-seed control for conditional k8 rule + 15 examples; NOT full L1/T3; CPU only",
           "pre_registration": "L1-6.8M-rule-cond-k8-nex15-context-预注册-v1-20261222.md", "steps": STEPS, "runs": []}
    for s in SEEDS:
        r = one(s); out["runs"].append(r); print(r, flush=True)
    out["mean_context_acc"] = round(sum(r["context_transformer_acc"] for r in out["runs"]) / len(out["runs"]), 4)
    out["fastweight_reference"] = 0.8359; out["static_deepreader_reference"] = 0.5859
    open(os.path.join(HERE, "l1_rule_cond_k8_nex15_context_full_results.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("MEAN", out["mean_context_acc"], flush=True)


if __name__ == "__main__":
    main()
