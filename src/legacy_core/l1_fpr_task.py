# -*- coding: utf-8 -*-
"""l1_fpr_task.py: Field-only Positional Recall (L1-b smoke/full pre-study).
field = real v13 card sequence with position embeddings; query = position token p;
target = field[p]; input contains no card content. CPU only; NOT a formal L1 gate.
"""
import argparse, json, os, random, time
import torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_mask_task import seqs

HERE = os.path.dirname(os.path.abspath(__file__))


def make_example(seq, g, fixed_pos=None):
    L = len(seq); pos = fixed_pos if fixed_pos is not None else int(torch.randint(1, L - 1, (1,), generator=g).item())
    return [pos], list(seq), int(seq[pos]), pos


def make_batch(seqs_batch, g, fixed_pos=None):
    xs, fs, ys = [], [], []
    for s in seqs_batch:
        x, f, y, pos = make_example(s, g, fixed_pos)
        xs.append(x); fs.append(f); ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(fs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def evaluate(m, orig_seqs, seed, use_field, use_pos_query=False):
    g = torch.Generator().manual_seed(seed + 777)
    xs, fs, ys = [], [], []
    for s in orig_seqs:
        pos = (len(s) - 1) // 2
        xs.append([pos]); fs.append(list(s)); ys.append(int(s[pos]))
    xs = torch.tensor(xs, dtype=torch.long); fs = torch.tensor(fs, dtype=torch.long); ys = torch.tensor(ys, dtype=torch.long)
    m.eval(); ok = 0; total = 0; loss_sum = 0.0
    with torch.no_grad():
        for i in range(0, len(xs), 8):
            x = xs[i:i+8]; f = fs[i:i+8] if use_field else None; y = ys[i:i+8]
            lg = m(x, f, use_pos_query=use_pos_query)[:, -1, :]
            loss_sum += float(F.cross_entropy(lg, y)) * len(y)
            ok += int((lg.argmax(-1) == y).sum()); total += len(y)
    return {"acc": round(ok / max(total, 1), 4), "ce": round(loss_sum / max(total, 1), 4), "n": total}


def train_one(seed, epochs, max_train, out):
    random.seed(seed); torch.manual_seed(seed)
    data = {}
    for mod in ("image", "music", "video", "text"):
        tr, dv = seqs(mod)
        data[mod] = (tr[:max_train] if max_train else tr, dv)
    cand = L1FieldCandidate(); base = L1FieldCandidate(); base.field_reader = None
    params = {"candidate": sum(p.numel() for p in cand.parameters()),
              "baseline_no_reader": sum(p.numel() for p in base.parameters())}
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    g = torch.Generator().manual_seed(seed + 11)
    steps = 0; t0 = time.time()
    for ep in range(epochs):
        cand.train(); base.train()
        for mod, (tr, dv) in data.items():
            if not tr: continue
            for i in range(0, len(tr), 8):
                x, f, y = make_batch(tr[i:i+8], g)
                lg = cand(x, f, use_pos_query=True)[:, -1, :]; loss = F.cross_entropy(lg, y)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
                lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
                opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
                steps += 1
    run = {"seed": seed, "steps": steps, "elapsed_s": round(time.time() - t0, 2), "params": params, "eval": {}}
    for mod, (tr, dv) in data.items():
        run["eval"][mod] = {"candidate": evaluate(cand, dv, seed, True, True),
                            "baseline_no_reader": evaluate(base, dv, seed, False),
                            "field_empty": evaluate(cand, dv, seed, False)}
        print(seed, mod, run["eval"][mod], flush=True)
    out["runs"].append(run)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[20261251])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "l1_fpr_smoke_results.json"))
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    if args.full:
        args.seeds = args.seeds or [20261251, 20261252, 20261253]
        args.epochs = args.epochs or 20
        args.max_train = args.max_train or 0
    out = {"note": "L1-b FPR field-only positional recall; smoke/full pre-study; NOT formal L1; CPU only; no spent sets",
           "pre_registration": "L1-6.8M-FPR-预注册-v1-20261222.md", "status": "full" if args.full else "smoke",
           "epochs": args.epochs, "max_train": args.max_train, "runs": []}
    for s in args.seeds:
        train_one(s, args.epochs, args.max_train, out)
    open(args.out, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
