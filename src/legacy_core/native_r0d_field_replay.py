# -*- coding: utf-8 -*-
"""native_r0d_field_replay.py: replay old text after R0c field-recall training; measure
field recall full/memoff + text CE tradeoff. No comments posted."""
import json, os, sys, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r0c_field_backbone as C

OUT = os.path.join(HERE, "native_r0d_field_replay_results.json")
BASE = os.path.join(HERE, "ckpt_r0c_field_backbone", "seed20261221_trained.pt")
CKPT_DIR = os.path.join(HERE, "ckpt_r0d_field_replay")
CHUNK = 64; SEED = 20261221


def text_stream():
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    s = []
    for c in cards:
        if c.get("split") != "train": continue
        s += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    return s


def recall_acc(m):
    with torch.no_grad():
        full = sum(int(int(C.logits_full(m, v).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
        off = sum(int(int(C.logits_off(m).argmax()) == C.VALS.index(v)) for v in C.VALS) / len(C.VALS)
    return round(full, 4), round(off, 4)


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    data = torch.tensor(text_stream(), dtype=torch.long)
    res = {"note": "R0d field-recall backbone + old-text replay sweep; same car; no comments posted",
           "base_checkpoint": BASE, "runs": []}
    for n in (0, 80, 160, 240):
        torch.manual_seed(SEED); random.seed(SEED)
        m, _ = T.load_dyn(BASE); m.field_ids = torch.zeros(0, dtype=torch.long)
        if n:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; pos = 0; rl = []; m.train()
            for step in range(1, n + 1):
                if pos + CHUNK > len(data): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
                chunk = data[pos:pos + CHUNK]; pos += CHUNK
                lg, tg = m.train_chunk(chunk); loss = F.cross_entropy(lg, tg)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                if m.param_version != seen:
                    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
                rl.append(float(loss.detach()))
            m.eval()
        full, off = recall_acc(m)
        text = R2.text_ce(m, True, True)
        r = {"replay_steps": n, "full_acc": full, "memoff_acc": off, "text_dev_ce": text,
             "active_neurons": int(m.dyn_active.sum())}
        res["runs"].append(r)
        os.makedirs(CKPT_DIR, exist_ok=True)
        torch.save({"seed": SEED, "model": m.state_dict(), "replay": n}, os.path.join(CKPT_DIR, "seed20261221_r%d.pt" % n))
        print(n, "full", full, "off", off, "text", text, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
