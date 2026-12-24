# -*- coding: utf-8 -*-
"""native_r2n_bit_readout.py: R2n — single-prompt 1,024-bit readout head on frozen r200
NativeFieldDyn hidden state (cat/sun prompts, no segment token); exam adapter, not autoregressive.
No comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r2n_bit_readout_results.json")
CKPT = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")


def main():
    torch.manual_seed(20261221); random.seed(20261221)
    m, _ = T.load_dyn(CKPT); m.eval()
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8"))
    sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = torch.tensor(E.img_bits(os.path.join(HERE, "asst_cat_crop.png")), dtype=torch.float32)
    sb = torch.tensor(E.img_bits(os.path.join(HERE, "sun_emoji.png")), dtype=torch.float32)
    hc = J.hidden(m, cp); hs = J.hidden(m, sp)
    X = torch.stack([hc, hs]); Y = torch.stack([cb, sb])
    head = nn.Linear(N.D, 1024); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for step in range(800):
        loss = F.binary_cross_entropy_with_logits(head(X), Y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        logits = head(X); pred = (logits > 0).int(); acc = (pred == Y.int()).float().mean(-1); iou = []
        for i in range(2):
            p = pred[i]; t = Y[i].int(); tp = int((p & t).sum()); fp = int((p & (1 - t)).sum()); fn = int(((1 - p) & t).sum())
            iou.append(round(tp / max(1, tp + fp + fn), 4))
    res = {"note": "R2n single-prompt 1,024-bit linear readout head on frozen r200 hidden (cat/sun); exam adapter, not autoregressive; no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()), "head_params": sum(p.numel() for p in head.parameters()),
           "loss": round(float(loss.detach()), 6),
           "cat": {"bit_acc": round(float(acc[0]), 4), "iou": iou[0], "exact": bool(pred[0].eq(Y[0].int()).all())},
           "sun": {"bit_acc": round(float(acc[1]), 4), "iou": iou[1], "exact": bool(pred[1].eq(Y[1].int()).all())},
           "text_dev_ce": R2.text_ce(m, True, True), "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
