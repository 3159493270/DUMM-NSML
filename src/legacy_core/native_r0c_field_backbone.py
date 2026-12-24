# -*- coding: utf-8 -*-
"""native_r0c_field_backbone.py: R0c — train the BACKBONE (not a readout head) to recall a value
stored in field_ids via query; full (field+query) vs memoff (query only). No comments posted."""
import json, os, sys, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r0c_field_backbone_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r0c_field_backbone", "seed20261221_trained.pt")
CKPT = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")
VALS = list(range(10, 26)); VI = torch.tensor(VALS)
STEPS, SEED = 600, 20261221


def field_seq(v): return [N.TAG_TEXT] + list("记".encode("utf-8")) + [int(v), N.EOS]
def query_seq(): return [N.TAG_TEXT] + list("这是几".encode("utf-8"))


def logits_full(m, v):
    m.field_ids = torch.tensor(field_seq(v), dtype=torch.long)
    inp = torch.cat([m._ctx(True), torch.tensor(query_seq(), dtype=torch.long)], 0)
    return m._op(inp)[-1][VI]


def logits_off(m):
    m.field_ids = torch.zeros(0, dtype=torch.long)
    return m._op(torch.tensor(query_seq(), dtype=torch.long))[-1][VI]


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(CKPT); m.train()
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; losses = []; random.seed(SEED)
    for step in range(1, STEPS + 1):
        v = random.choice(VALS); y = torch.tensor([VALS.index(v)])
        lg = logits_full(m, v); loss = F.cross_entropy(lg[None], y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
    m.eval()
    with torch.no_grad():
        full_hit = 0; off_hit = 0
        for v in VALS:
            full_hit += int(int(logits_full(m, v).argmax()) == VALS.index(v))
            off_hit += int(int(logits_off(m).argmax()) == VALS.index(v))
        full_acc = full_hit / len(VALS); off_acc = off_hit / len(VALS)
        off_logits = logits_off(m)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "r0c_field_backbone"}, NEW_CKPT)
    res = {"note": "R0c field recall trained into backbone (no readout head); field=记+value, query=这是几; full vs memoff; no comments posted",
           "base_checkpoint": CKPT, "checkpoint": NEW_CKPT, "steps": STEPS, "vals": len(VALS),
           "loss_first": round(losses[0], 4), "loss_last100": round(sum(losses[-100:]) / 100, 4),
           "full_acc": round(full_acc, 4), "memoff_acc": round(off_acc, 4), "chance": round(1 / len(VALS), 4),
           "active_neurons": int(m.dyn_active.sum()), "text_dev_ce": R2.text_ce(m, True, True),
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
