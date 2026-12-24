# -*- coding: utf-8 -*-
"""l1_future_diag.py: diagnostic — field-augmented next-token prediction.
input = card prefix; field = full card; target = next token after prefix.
NOT L1 full; CPU only; source-disjoint dev for image/music/video; text same-source.
"""
import argparse, json, os, time, torch
import torch.nn.functional as F
from l1_field_probe import L1FieldCandidate, V
from l1_mask_task import seqs

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--modality", default="text"); ap.add_argument("--steps", type=int, default=500); ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    torch.manual_seed(20261251); g = torch.Generator().manual_seed(20261251)
    tr, dv = seqs(args.modality)
    def ex(seqs_list):
        xs, fs, ys = [], [], []
        for s in seqs_list:
            cut = (len(s) - 1) // 2
            xs.append(list(s[:cut])); fs.append(list(s)); ys.append(int(s[cut]))
        return xs, fs, ys
    cand = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256)
    base = L1FieldCandidate(vocab=V, d=300, layers=6, heads=4, ff=1200, seq=256); base.field_reader = None
    opt = torch.optim.Adam(cand.parameters(), lr=5e-4); opt_b = torch.optim.Adam(base.parameters(), lr=5e-4)
    t0 = time.time()
    for step in range(args.steps):
        idx = torch.randint(0, len(tr), (args.batch,), generator=g)
        xs, fs, ys = ex([tr[int(i)] for i in idx])
        x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
        cand.train(); base.train()
        lg = cand(x, f, use_pos_query=False)[:, -1, :]; loss = F.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0); opt.step()
        lb = base(x, None)[:, -1, :]; loss_b = F.cross_entropy(lb, y)
        opt_b.zero_grad(); loss_b.backward(); torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0); opt_b.step()
    xs, fs, ys = ex(dv); x = torch.tensor(xs, dtype=torch.long); f = torch.tensor(fs, dtype=torch.long); y = torch.tensor(ys, dtype=torch.long)
    cand.eval(); base.eval(); ok_a = ok_b = ok_c = 0; n = 0
    with torch.no_grad():
        for i in range(0, len(x), 32):
            xx = x[i:i+32]; ff = f[i:i+32]; yy = y[i:i+32]
            ok_a += int((cand(xx, ff, use_pos_query=False)[:, -1, :].argmax(-1) == yy).sum())
            ok_b += int((base(xx, None)[:, -1, :].argmax(-1) == yy).sum())
            ok_c += int((cand(xx, None)[:, -1, :].argmax(-1) == yy).sum()); n += len(yy)
    out = {"note": "field-augmented next-token diagnostic only; NOT L1 result", "modality": args.modality,
           "steps": args.steps, "batch": args.batch, "train_cards": len(tr), "dev_cards": len(dv),
           "params": {"candidate": sum(p.numel() for p in cand.parameters()), "baseline": sum(p.numel() for p in base.parameters())},
           "elapsed_s": round(time.time() - t0, 1), "candidate_acc": round(ok_a / n, 4), "baseline_acc": round(ok_b / n, 4), "field_empty_acc": round(ok_c / n, 4), "n": n}
    open(os.path.join(HERE, f"l1_future_diag_{args.modality}.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
