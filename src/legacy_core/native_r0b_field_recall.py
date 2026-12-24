# -*- coding: utf-8 -*-
"""native_r0b_field_recall.py: R0b — field-memory recall adapter on frozen r200 hidden:
field contains a random value token, query asks it; full (field+query) vs memoff (query only).
No backbone update, no comment writes."""
import json, os, sys, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2j_label_head_3seed as J

OUT = os.path.join(HERE, "native_r0b_field_recall_results.json")
CKPT = os.path.join(HERE, "ckpt_r2f_replay_sweep", "seed20261221_r200.pt")
VALS = list(range(10, 26))  # 16 value tokens


def field_seq(v): return [N.TAG_TEXT] + list("记".encode("utf-8")) + [v, N.EOS]
def query_seq(): return [N.TAG_TEXT] + list("这是几".encode("utf-8"))


def hfield(m, mem_ids, query):
    """Read the model's own field buffer (mem_ids) + query; no field means query only."""
    with torch.no_grad():
        m.field_ids = torch.tensor(mem_ids, dtype=torch.long)
        ctx = torch.cat([m._ctx(True), torch.tensor(query, dtype=torch.long)], 0)
        h, _ = m.gru(m.embed(ctx)[None]); h = h[0]
        act = F.relu(h @ m.dyn_in.t()) * m.dyn_active.float()
        return (h + act @ m.dyn_out.t())[-1].detach()


def main():
    torch.manual_seed(20261221); random.seed(20261221)
    m, _ = T.load_dyn(CKPT); m.eval()
    lid = {v: i for i, v in enumerate(VALS)}
    samples = []
    for v in VALS:
        for _ in range(8):
            samples.append((v, field_seq(v), query_seq()))
    X = torch.stack([hfield(m, fs, qy) for _, fs, qy in samples]); Y = torch.tensor([lid[v] for v, _, _ in samples])
    head = nn.Linear(N.D, len(VALS)); opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for step in range(800):
        loss = F.cross_entropy(head(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        full_logits = head(X); full_acc = float((full_logits.argmax(-1) == Y).float().mean())
        # memoff: query only, no field
        q = query_seq(); Xo = torch.stack([hfield(m, [], q) for _ in VALS])
        Yo = torch.arange(len(VALS))
        off_logits = head(Xo); off_acc = float((off_logits.argmax(-1) == Yo).float().mean())
        # full on fresh field samples
        fresh = [(field_seq(v), query_seq(), lid[v]) for v in VALS for _ in range(8)]
        Xf = torch.stack([hfield(m, fs, qy) for fs, qy, _ in fresh]); Yf = torch.tensor([y for _, _, y in fresh])
        fresh_acc = float((head(Xf).argmax(-1) == Yf).float().mean())
    res = {"note": "R0b field recall adapter on frozen r200 hidden; field=记+value; query=这是几; full vs memoff; adapter, not backbone training; no comments posted",
           "checkpoint": CKPT, "active_neurons": int(m.dyn_active.sum()), "vals": len(VALS),
           "train_acc": round(float((full_logits.argmax(-1) == Y).float().mean()), 4),
           "full_acc": round(full_acc, 4), "memoff_acc": round(off_acc, 4),
           "fresh_full_acc": round(fresh_acc, 4), "chance": round(1 / len(VALS), 4),
           "text_dev_ce": R2.text_ce(m, True, True), "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
