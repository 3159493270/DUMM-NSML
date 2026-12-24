# -*- coding: utf-8 -*-
"""l1_fpr_6p8_diag_mod.py: 6.8M FPR learnability diagnostic for a chosen modality."""
import argparse, json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_mask_task import seqs

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--modality", default="text"); ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = seqs(args.modality)
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256); base.field_reader = None
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(args.steps):
        idx = torch.randint(0, len(tr), (args.batch,), generator=g)
        fs = torch.tensor([tr[int(i)] for i in idx], dtype=torch.long)
        pos = torch.randint(1, fs.size(1) - 1, (args.batch,), generator=g)
        x = pos.unsqueeze(1); y = fs[torch.arange(args.batch), pos]
        cand.train(); base.train()
        lg = cand(x, fs, use_pos_query=True)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    xs, fs, ys = [], [], []
    for s in dv:
        for p in range(1, len(s) - 1):
            xs.append([p]); fs.append(s); ys.append(int(s[p]))
    xs = torch.tensor(xs, dtype=torch.long); fs = torch.tensor(fs, dtype=torch.long); ys = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(xs), 32):
            x = xs[i:i+32]; f = fs[i:i+32]; y = ys[i:i+32]
            ok_a += int((cand(x, f, use_pos_query=True)[:, -1, :].argmax(-1) == y).sum())
            ok_b += int((base(x, None)[:, -1, :].argmax(-1) == y).sum())
            ok_c += int((cand(x, None)[:, -1, :].argmax(-1) == y).sum())
            n += len(y)
    out = {"note": "6.8M FPR learnability diagnostic only; NOT L1 result; variable positions",
           "modality": args.modality, "train_cards": len(tr), "dev_cards": len(dv), "steps": args.steps, "batch": args.batch,
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "candidate_acc": round(ok_a / n, 4),
           "baseline_acc": round(ok_b / n, 4), "candidate_empty_acc": round(ok_c / n, 4), "n_eval": n}
    open(os.path.join(HERE, f"l1_fpr_6p8_diag_{args.modality}.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
