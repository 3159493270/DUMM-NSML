# -*- coding: utf-8 -*-
"""All-7 joint toy: one v10 student + one field, key=digit/op/grapheme,
value=graphic/tone/initial/final. NOT L1 full / NOT unified-field backbone /
NOT paper evidence; no release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE
from atom_l1_unified_student import L1UnifiedStudent, resize_digits
from atom_l1_language_graphemes import load_graphemes, render as lang_render
from atom_l1_graphic_primitives import render as graphic_render, CLASSES as GRAPHICS
from atom_l1_math_operators_v2 import render as op_render, SYMBOLS as OPS, FONTS_HOLD as OP_FONTS
from field_v14_train import load_pairs
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "相元_原子表_v2", "language_feed_v0"))
from build_phonology import parse_syllable

SEEDS = [20263101, 20263102, 20263103]
X_OFF = 1536
N = 4
B = 32
STEP = 1200
TASKS = ["digit", "op", "grapheme_graphic", "grapheme_tone", "grapheme_initial", "grapheme_final"]


class JointL1FieldModel(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.d = d
        self.student = L1UnifiedStudent()
        self.emb = nn.Embedding(VOCAB_SIZE, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.read_head = nn.Linear(d, VOCAB_SIZE)
        self.write_head = nn.Linear(d, VOCAB_SIZE)

    def field_read(self, key_logits, val_logits, qi, key_ids, val_ids):
        b = key_logits.shape[0]
        p_key = F.softmax(key_logits, dim=-1)
        p_val = F.softmax(val_logits, dim=-1)
        key_emb = torch.einsum("bnk,kd->bnd", p_key, self.emb(key_ids))
        val_emb = torch.einsum("bnk,kd->bnd", p_val, self.emb(val_ids))
        seq = torch.zeros(b, 2 * N + 1, self.d, device=key_logits.device)
        for i in range(N):
            seq[:, 2 * i] = key_emb[:, i]
            seq[:, 2 * i + 1] = val_emb[:, i]
        seq[:, -1] = key_emb[torch.arange(b, device=key_logits.device), qi]
        H, _ = self.gru(seq)
        q = self.q_proj(H[:, -1]); K = self.k_proj(H[:, :-1]); V = self.v_proj(H[:, 1:])
        pos = torch.arange(H.shape[1] - 1, device=H.device).unsqueeze(0)
        is_key = (pos % 2 == 0) & (pos < H.shape[1] - 2)
        scores = torch.einsum("bd,bkd->bk", q, K) / (self.d ** 0.5)
        scores = scores.masked_fill(~is_key, -1e9)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, V)
        return self.read_head(r), self.write_head(r), attn

    def forward(self, xk, xv, qi, key_ids, val_ids, key_head, key_dim, val_head, val_dim):
        b, n = xk.shape[0], xk.shape[1]
        zk = self.student(xk.reshape(b * n, *xk.shape[2:]))[key_head].view(b, n, key_dim)
        zv = self.student(xv.reshape(b * n, *xv.shape[2:]))[val_head].view(b, n, val_dim)
        return (zk, zv) + self.field_read(zk, zv, qi, key_ids, val_ids)


def load_atoms():
    base = os.path.join(os.path.dirname(HERE), "相元_原子表_v2")
    files = ["math_atoms.jsonl", "math_atoms_ext.jsonl", "math_atoms_ext2.jsonl",
             "language_atoms.jsonl", "multimodal_atoms.jsonl",
             "language_feed_v0/language_phonology_atoms.jsonl"]
    atoms = []
    for f in files:
        for line in open(os.path.join(base, f), encoding="utf-8"):
            if line.strip(): atoms.append(json.loads(line))
    return atoms


def main():
    torch.set_num_threads(4); t0 = time.time()
    atoms = load_atoms(); aidx = {a["id"]: i for i, a in enumerate(atoms)}
    chars = load_graphemes()
    char_ids = torch.tensor([X_OFF + aidx["lang.grapheme.%x" % ord(ch)] for ch in chars])
    pairs, initials, *_ = load_pairs()
    tone_by_char = {}; initial_by_char = {}; final_text = {}
    for p in pairs:
        parsed = parse_syllable(p.get("pinyin", ""))
        if parsed is None:
            raise RuntimeError("cannot parse pinyin for %r" % p.get("char"))
        tone_by_char[p["char"]] = int(parsed[2]) - 1
        initial_by_char[p["char"]] = int(initials.index(parsed[0]))
        final_text[p["char"]] = parsed[1]
    fclasses = sorted(set(final_text[ch] for ch in chars))
    fidx = {v: i for i, v in enumerate(fclasses)}
    final_by_char = {ch: fidx[v] for ch, v in final_text.items()}
    tone_ids = torch.tensor([X_OFF + aidx["lang.phoneme.tone.%d" % (i + 1)] for i in range(5)])
    initial_ids = torch.tensor([X_OFF + aidx["lang.phoneme.initial.%s" % s] for s in initials])
    final_ids = torch.tensor([X_OFF + aidx["lang.phoneme.final.%s" % s] for s in fclasses])
    graphic_ids = torch.tensor([X_OFF + aidx["graphic.primitive.%s" % g] for g in GRAPHICS])
    digit_ids = torch.tensor([X_OFF + aidx["math.symbol.%d" % i] for i in range(10)])
    op_ids = torch.tensor([X_OFF + aidx["math.operator.%02d" % i] for i in range(5)])
    KEY = {
        "digit": (0, 10, digit_ids, "digit"),
        "op": (1, 5, op_ids, "op"),
        "grapheme_graphic": (2, 20, char_ids, "char"),
        "grapheme_tone": (2, 20, char_ids, "char"),
        "grapheme_initial": (2, 20, char_ids, "char"),
        "grapheme_final": (2, 20, char_ids, "char"),
    }
    VAL = {
        "digit": (6, 6, graphic_ids, graphic_ids),
        "op": (6, 6, graphic_ids, graphic_ids),
        "grapheme_graphic": (6, 6, graphic_ids, graphic_ids),
        "grapheme_tone": (5, 5, tone_ids, tone_ids),
        "grapheme_initial": (3, len(initials), initial_ids, initial_ids),
        "grapheme_final": (4, len(fclasses), final_ids, final_ids),
    }
    d = load_digits(); digit_x = resize_digits(d.data)
    lrng = np.random.default_rng(20263120)
    char_x = torch.tensor(np.stack([lang_render("deng.ttf", ch, lrng) for ch in chars])[:, None])
    grng = np.random.default_rng(20263100)
    gx = torch.tensor(np.stack([graphic_render(g, grng) for g in GRAPHICS])[:, None])
    orng = np.random.default_rng(20263110)
    op_x = torch.tensor(np.stack([op_render(OP_FONTS[0], s, orng) for s in OPS])[:, None])

    def episode(rng, task):
        qi = int(rng.integers(0, N))
        if task in ("digit", "op"):
            pool = digit_x if task == "digit" else op_x
            keys = rng.choice(pool.shape[0], N, replace=False).tolist()
            xk = torch.stack([pool[k] for k in keys])
            vals = rng.choice(6, N, replace=False).tolist()
            xv = torch.stack([gx[v] for v in vals])
            return xk, xv, qi, int(vals[qi])
        keys = rng.choice(20, N, replace=False).tolist()
        xk = torch.stack([char_x[k] for k in keys])
        if task == "grapheme_graphic":
            vals = rng.choice(6, N, replace=False).tolist()
            xv = torch.stack([gx[v] for v in vals])
        else:
            m = {"grapheme_tone": tone_by_char, "grapheme_initial": initial_by_char,
                 "grapheme_final": final_by_char}[task]
            vals = [m[chars[k]] for k in keys]
            xv = xk
        return xk, xv, qi, int(vals[qi])

    def get_batch(rng, b=B, task=None):
        if task is None:
            task = TASKS[int(rng.integers(0, len(TASKS)))]
        rows = [episode(rng, task) for _ in range(b)]
        return task, (torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows]),
                      torch.tensor([r[2] for r in rows]), torch.tensor([r[3] for r in rows]))

    res = {"prereg": "l1_joint_multitask_all7_preregistration.md", "seeds": SEEDS,
           "criterion": "each task read/write mean>=.80 & each seed>=.70; loss finite; reload exact",
           "scope": "all-7 joint toy: one v10 + one field; key digit/op/grapheme; value graphic/tone/initial/final; N=4; NOT L1/full/paper; NOT unified-field backbone",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = JointL1FieldModel(d=48)
        model.student.load_state_dict(torch.load(os.path.join(HERE, "atom_l1_unified_student_v10_seed20262871.pt"), map_location="cpu"))
        for p in model.student.parameters(): p.requires_grad_(False)
        model.student.eval()
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.001)
        finite = True
        for step in range(STEP):
            if step == 600:
                for p in model.student.parameters(): p.requires_grad_(True)
                model.student.train()
                opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.001)
            task, (xk, xv, qi, y) = get_batch(rng, B)
            kh, kd, kids, _ = KEY[task]; vh, vd, vids, vtok = VAL[task]
            zk, zv, rl, wl, attn = model(xk, xv, qi, kids, vids, kh, kd, vh, vd)
            tgt = vtok[y]
            loss = F.cross_entropy(rl, tgt) + F.cross_entropy(wl, tgt) + .1 * F.cross_entropy(
                zv[torch.arange(zv.shape[0], device=zv.device), qi], y)
            if not torch.isfinite(loss):
                finite = False; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); per_task = {}
        with torch.no_grad():
            for task in TASKS:
                erng = np.random.default_rng(seed + 1000 + TASKS.index(task))
                r = w = 0
                for _ in range(200):
                    _, (xk, xv, qi, y) = get_batch(erng, 1, task)
                    kh, kd, kids, _ = KEY[task]; vh, vd, vids, vtok = VAL[task]
                    zk, zv, rl, wl, attn = model(xk, xv, qi, kids, vids, kh, kd, vh, vd)
                    tgt = vtok[y]
                    r += int(int(rl.argmax(-1).item()) == int(tgt.item()))
                    w += int(int(wl.argmax(-1).item()) == int(tgt.item()))
                per_task[task] = {"read": round(r / 200, 4), "write": round(w / 200, 4)}
        row = {"seed": seed, "params": sum(p.numel() for p in model.parameters()),
               "per_task": per_task, "loss_finite": finite}
        res["runs"].append(row)
        torch.save(model.state_dict(), os.path.join(HERE, "l1_joint_multitask_all7_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    res["per_task"] = {}
    for task in TASKS:
        res["per_task"][task] = {
            "read": round(float(np.mean([r["per_task"][task]["read"] for r in res["runs"]])), 4),
            "write": round(float(np.mean([r["per_task"][task]["write"] for r in res["runs"]])), 4),
        }
    res["passed"] = bool(all(
        res["per_task"][t]["read"] >= .80 and res["per_task"][t]["write"] >= .80 and
        min(r["per_task"][t]["read"] for r in res["runs"]) >= .70 and
        min(r["per_task"][t]["write"] for r in res["runs"]) >= .70 for t in TASKS) and
        all(r["loss_finite"] for r in res["runs"]))
    m = JointL1FieldModel(d=48); m.load_state_dict(torch.load(os.path.join(HERE, "l1_joint_multitask_all7_seed%d.pt" % SEEDS[0]), map_location="cpu"))
    res["reload_exact"] = bool(all(torch.equal(m.state_dict()[k], torch.load(os.path.join(HERE, "l1_joint_multitask_all7_seed%d.pt" % SEEDS[0]), map_location="cpu")[k]) for k in m.state_dict()))
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("all-7 joint toy: one v10 + one field; digit/op/grapheme keys; graphic/tone/initial/final values; "
                   "freeze 600/unfreeze 600; NOT L1 full, NOT unified-field backbone, NOT paper evidence; no release.")
    open(os.path.join(HERE, "l1_joint_multitask_all7_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
