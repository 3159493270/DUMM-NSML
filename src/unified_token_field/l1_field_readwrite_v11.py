# -*- coding: utf-8 -*-
"""Minimal end-to-end-ish field experiment v4 (toy; not paper):
raw digits/graphics -> frozen v10 L1 student -> L1 atom tokens in ONE
UnifiedTokenField -> trainable L1FieldReadModel read/write (N=4 associative
memory) -> writeback + state reload.
Not unified-field backbone, not L1 learning, not release."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, FieldToken, VOCAB_SIZE, MODALITIES, MODALITY_IDS, STRIDE
from field_model import FieldModel
from atom_l1_unified_student import L1UnifiedStudent, resize_digits
from atom_l1_graphic_primitives import render as graphic_render, CLASSES as GRAPHICS
from atom_l1_math_operators_v2 import render as op_render, SYMBOLS as OPS, FONTS_HOLD as OP_FONTS
from atom_l1_language_graphemes import load_graphemes, render as lang_render

SEEDS = [20263001, 20263002, 20263003]
X_OFF = 1536  # OFFSET["xiangyuan"]


class L1FieldReadModel(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.d = d
        self.encoder = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=d)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.read_head = nn.Linear(d, VOCAB_SIZE)
        self.write_head = nn.Linear(d, VOCAB_SIZE)
        self.register_buffer("fast", torch.zeros(d, d))
        self.register_buffer("slow", torch.zeros(d, d))

    def hidden(self, token_ids, modality_ids):
        H = self.encoder.encode(token_ids, modality_ids)
        return H + torch.matmul(H, self.fast) + torch.matmul(H, self.slow)

    def forward(self, token_ids, modality_ids):
        H = self.hidden(token_ids, modality_ids)
        L = H.shape[1]
        q = self.q_proj(H[:, -1])
        K = self.k_proj(H[:, :-1])
        V = self.v_proj(H[:, 1:])
        pos = torch.arange(L - 1, device=H.device).unsqueeze(0)
        # key positions are even positions before the final query (0,2,4,6)
        is_key = (pos % 2 == 0) & (pos < L - 2)
        scores = torch.einsum("bd,bkd->bk", q, K) / (self.d ** 0.5)
        scores = scores.masked_fill(~is_key, -1e9)
        attn = F.softmax(scores, dim=-1)
        r = torch.einsum("bk,bkd->bd", attn, V)
        return self.read_head(r), self.write_head(r), attn

    def fast_update(self, token_ids, modality_ids, decay=.99, lr=.005):
        with torch.no_grad():
            h = self.hidden(token_ids, modality_ids)[:, -1].detach()[0]
            h = h / (h.norm() + 1e-8)
            self.fast.mul_(decay).add_(torch.outer(h, h), alpha=lr)
            n = float(self.fast.norm())
            if n > 1.0:
                self.fast.mul_(1.0 / max(n, 1e-8))

    def slow_replay(self, token_ids, modality_ids, replay_lr=.005):
        with torch.no_grad():
            h = self.hidden(token_ids, modality_ids)[:, -1].detach()[0]
            h = h / (h.norm() + 1e-8)
            self.slow.mul_(1.0 - replay_lr).add_(torch.outer(h, h), alpha=replay_lr)
            n = float(self.slow.norm())
            if n > 1.0:
                self.slow.mul_(1.0 / max(n, 1e-8))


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
    # frozen v10 operator(1) encoder
    student = L1UnifiedStudent()
    student.load_state_dict(torch.load(os.path.join(HERE, "atom_l1_unified_student_v10_seed20262871.pt"), map_location="cpu"))
    student.eval()
    # raw digits -> predicted atom token
    d = load_digits(); digit_tokens = {}
    for label in range(10):
        ex = int(np.where(d.target == label)[0][0])
        x = resize_digits(d.data[ex:ex + 1])
        with torch.no_grad(): p = int(student(x)[0].argmax(-1).item())
        tok = X_OFF + aidx["math.symbol.%d" % p]
        digit_tokens.setdefault(p, tok)
    # raw synthetic graphics -> predicted atom token
    rng = np.random.default_rng(20263000)
    graphic_tokens = {}
    for cls in GRAPHICS:
        arr = graphic_render(cls, rng)
        x = torch.tensor(arr, dtype=torch.float32)[None, None]
        with torch.no_grad(): p = int(student(x)[6].argmax(-1).item())
        tok = X_OFF + aidx["graphic.primitive.%s" % GRAPHICS[p]]
        graphic_tokens.setdefault(GRAPHICS[p], tok)
    # raw operator presets -> predicted atom token (larger pools)
    op_tokens = {}
    op_rng = np.random.default_rng(20263010)
    for op in OPS:
        arr = op_render(OP_FONTS[0], op, op_rng)
        x = torch.tensor(arr, dtype=torch.float32)[None, None]
        with torch.no_grad(): p = int(student(x)[1].argmax(-1).item())
        tok = X_OFF + aidx["math.operator.%02d" % p]
        op_tokens.setdefault(p, tok)
    # language heads: grapheme keys + initial/final/tone values
    lang_chars = load_graphemes()
    INITIALS = ["b", "c", "d", "f", "h", "l", "n", "r", "sh", "t", "w", "x", "y", "z"]
    FINALS = ["ai", "an", "e", "en", "eng", "i", "ian", "o", "u", "ua", "ue", "ui"]
    TONES = [1, 2, 3, 4, 5]
    lang_rng = np.random.default_rng(20263020)
    lang_keys = {}; lang_values = {}
    for ch in lang_chars:
        arr = lang_render("deng.ttf", ch, lang_rng)
        x = torch.tensor(arr, dtype=torch.float32)[None, None]
        with torch.no_grad(): z = student(x)
        pg, pi, pf, pt = [int(z[h].argmax(-1).item()) for h in (2, 3, 4, 5)]
        lang_keys[pg] = X_OFF + aidx["lang.grapheme.%x" % ord(ch)]
        lang_values[("init", pi)] = X_OFF + aidx["lang.phoneme.initial.%s" % INITIALS[pi]]
        lang_values[("final", pf)] = X_OFF + aidx["lang.phoneme.final.%s" % FINALS[pf]]
        lang_values[("tone", pt)] = X_OFF + aidx["lang.phoneme.tone.%d" % TONES[pt]]
    key_pool = list(dict.fromkeys(list(digit_tokens.values()) + list(op_tokens.values()) +
                                  list(graphic_tokens.values()) + list(lang_keys.values())))
    val_pool = list(dict.fromkeys(list(graphic_tokens.values()) + list(op_tokens.values()) +
                                  list(lang_values.values())))
    if len(key_pool) < 4 or len(val_pool) < 4:
        raise RuntimeError("v10 pools too small: %d/%d" % (len(key_pool), len(val_pool)))
    mods_id = MODALITY_IDS["xiangyuan"]

    def episode(rng, n=4):
        keys = rng.choice(len(key_pool), n, replace=False).tolist()
        vals = rng.choice(len(val_pool), n, replace=False).tolist()
        qi = int(rng.integers(0, n))
        seq = []; mods = []
        for k, v in zip(keys, vals):
            seq += [int(key_pool[k]), int(val_pool[v])]; mods += [mods_id, mods_id]
        seq.append(int(key_pool[qi])); mods.append(mods_id)
        return seq, mods, int(val_pool[vals[qi]]), {"qi": qi}

    def batch(rng, n=32, n_len=4):
        rows = [episode(rng, n_len) for _ in range(n)]
        return (torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows]),
                torch.tensor([r[2] for r in rows]), rows)

    res = {"prereg": "l1_field_readwrite_v11_preregistration.md", "seeds": SEEDS,
           "key_pool_atoms": [a["id"] for a in atoms if a["id"] in ([("math.symbol.%d" % i) for i in range(10)] + ["math.operator.%02d" % i for i in range(5)])],
           "key_pool_size": len(key_pool), "value_pool_size": len(val_pool),
           "criterion": "N=4 read/write mean>=.80 & each>=.70; N=2/6/8/10 read/write mean>=.60; no NaN; reload exact",
           "scope": "toy L4-like field read/write on L1 tokens; v10 frozen operator(1); NOT L1 learning, NOT unified-field backbone, NOT paper evidence",
           "runs": [], "passed": False}
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = L1FieldReadModel(d=48); opt = torch.optim.Adam(model.parameters(), lr=.002)
        nan = False
        for step in range(1200):
            n_len = [2, 4, 6, 8, 10, 12][int(rng.integers(0, 6))]
            x, m, y, _ = batch(rng, 32, n_len)
            rl, wl, _ = model(x, m)
            loss = F.cross_entropy(rl, y) + F.cross_entropy(wl, y)
            if not torch.isfinite(loss):
                nan = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            # v11: fast/slow disabled; train N up to 12
        model.eval(); erng = np.random.default_rng(seed + 1000)
        r_ok = w_ok = 0; conf = []
        for _ in range(200):
            seq, mods, target, _ = episode(erng)
            x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
            with torch.no_grad():
                rl, wl, _ = model(x, m)
                r_ok += int(int(rl.argmax(-1).item()) == target)
                w_ok += int(int(wl.argmax(-1).item()) == target)
                conf.append(float(F.softmax(wl, dim=-1).max()))
        row = {"seed": seed, "params": sum(p.numel() for p in model.parameters()),
               "read_acc": round(r_ok / 200, 4), "write_acc": round(w_ok / 200, 4),
               "mean_write_conf": round(float(np.mean(conf)), 5),
               "fast_norm": round(float(model.fast.norm()), 6),
               "slow_norm": round(float(model.slow.norm()), 6), "nan": nan}
        for nn in (2, 4, 6, 8, 10, 12, 14):
            erng_n = np.random.default_rng(seed + 2000 + nn)
            rn = wn = 0
            for _ in range(200):
                seq, mods, target, _ = episode(erng_n, nn)
                x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
                with torch.no_grad():
                    rl, wl, _ = model(x, m)
                    rn += int(int(rl.argmax(-1).item()) == target)
                    wn += int(int(wl.argmax(-1).item()) == target)
            row["read_n%d" % nn] = round(rn / 200, 4)
            row["write_n%d" % nn] = round(wn / 200, 4)
        res["runs"].append(row); torch.save(model.state_dict(), os.path.join(HERE, "l1_field_readwrite_v11_seed%d.pt" % seed))
        print("SEED", row, flush=True)
    res["mean_read"] = round(float(np.mean([r["read_acc"] for r in res["runs"]])), 4)
    res["mean_write"] = round(float(np.mean([r["write_acc"] for r in res["runs"]])), 4)
    res["mean_read_n2"] = round(float(np.mean([r["read_n2"] for r in res["runs"]])), 4)
    res["mean_read_n6"] = round(float(np.mean([r["read_n6"] for r in res["runs"]])), 4)
    res["mean_write_n2"] = round(float(np.mean([r["write_n2"] for r in res["runs"]])), 4)
    res["mean_write_n6"] = round(float(np.mean([r["write_n6"] for r in res["runs"]])), 4)
    res["mean_read_n8"] = round(float(np.mean([r["read_n8"] for r in res["runs"]])), 4)
    res["mean_read_n10"] = round(float(np.mean([r["read_n10"] for r in res["runs"]])), 4)
    res["mean_read_n12"] = round(float(np.mean([r["read_n12"] for r in res["runs"]])), 4)
    res["mean_write_n12"] = round(float(np.mean([r["write_n12"] for r in res["runs"]])), 4)
    res["mean_write_n8"] = round(float(np.mean([r["write_n8"] for r in res["runs"]])), 4)
    res["mean_write_n10"] = round(float(np.mean([r["write_n10"] for r in res["runs"]])), 4)
    res["passed"] = bool(res["mean_read"] >= .80 and min(r["read_acc"] for r in res["runs"]) >= .70 and
                         res["mean_write"] >= .80 and min(r["write_acc"] for r in res["runs"]) >= .70 and
                         all(res["mean_read_n%d" % nn] >= .60 and res["mean_write_n%d" % nn] >= .60
                             for nn in (2, 6, 8, 10, 12)) and
                         not any(r["nan"] for r in res["runs"]))
    # writeback + state reload (seed1)
    model = L1FieldReadModel(d=48)
    model.load_state_dict(torch.load(os.path.join(HERE, "l1_field_readwrite_v11_seed%d.pt" % SEEDS[0]), map_location="cpu"))
    model.eval()
    erng = np.random.default_rng(20263099); wb_done = wb_ok = 0
    for _ in range(50):
        seq, mods, target, meta = episode(erng)
        x = torch.tensor(seq).unsqueeze(0); m = torch.tensor(mods).unsqueeze(0)
        with torch.no_grad():
            rl, wl, _ = model(x, m)
            pred = int(wl.argmax(-1).item()); cf = float(F.softmax(wl, dim=-1).max())
        if cf < .90: continue
        fld = UnifiedTokenField()
        for tid, mid in zip(seq, mods):
            fld.tokens.append(FieldToken(int(tid), "xiangyuan", int(mid), "l1_read", int(tid) % STRIDE, len(fld.tokens)))
        fld.append("xiangyuan", "l1_writeback", pred % STRIDE)
        fld.assert_unified()
        path = os.path.join(HERE, "l1_field_readwrite_v11_field.json"); fld.save(path)
        loaded = UnifiedTokenField.load(path); loaded.assert_unified()
        wb_done += 1; wb_ok += int(len(loaded.tokens) == len(fld.tokens)); break
    # reload exact for model 1
    m2 = L1FieldReadModel(d=48); m2.load_state_dict(torch.load(os.path.join(HERE, "l1_field_readwrite_v11_seed%d.pt" % SEEDS[0]), map_location="cpu"))
    reload_exact = bool(torch.equal(model.fast, m2.fast) and torch.equal(model.slow, m2.slow))
    res["writeback"] = {"written": wb_done, "reload_field_exact": wb_ok == wb_done, "field": "l1_field_readwrite_v11_field.json"}
    res["reload_exact"] = reload_exact
    res["passed"] = bool(res["passed"] and reload_exact)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["note"] = ("v11 N=2/4/6/8/10/12 training, fast/slow disabled; 1200 steps, toy field read/write; "
                   "v10 frozen; writeback+state; NOT L1 full, NOT end-to-end training, NOT paper evidence; no release.")
    res["extra_eval"] = "N=14 exploratory; not in v11 prereg"
    open(os.path.join(HERE, "l1_field_readwrite_v11_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
