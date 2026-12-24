# -*- coding: utf-8 -*-
"""native_r2g_multimodal_label.py: aligned label-window training for the multimodal exam
(same NativeFieldDyn; media tail + [EOS,TAG_TEXT] -> title label); re-test label exact + text CE.
No comment writes; read-only material."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r2g_multimodal_label_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2g_mm", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r2f_replay", "seed20261221_trained.pt")
CHUNK, STEPS, SEED = 64, 1500, 20261221


def make_item(tag, tokens, label):
    lab = list(str(label).encode("utf-8"))
    overhead = 1 + 2 + 1  # tag + [EOS,TAG_TEXT] + final EOS
    tok_len = max(0, CHUNK - overhead - len(lab))
    toks = [int(t) & 255 for t in tokens][-tok_len:] if tok_len else []
    prompt = [tag] + toks + [N.EOS, N.TAG_TEXT]
    chunk = prompt + lab + [N.EOS]
    return chunk, len(prompt)


def load_items(split):
    items = []
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        for c in cards:
            if c.get("split") != split: continue
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            label = str(c.get("title", ""))
            if not label: continue
            chunk, plen = make_item(tag, toks, label)
            items.append((chunk, plen, label, mod))
    return items


def eval_mm(m):
    out = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        items = [c for c in cards if c.get("split") == "dev"]
        ex = 0; samples = []
        for c in items:
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            label = str(c.get("title", ""))
            lab = list(label.encode("utf-8"))
            tok_len = max(0, CHUNK - 4 - len(lab))
            prompt = [tag] + (toks[-tok_len:] if tok_len else []) + [N.EOS, N.TAG_TEXT]
            ids = E.gen_text(m, prompt, max_new=48)
            got = bytes([x for x in ids if 0 <= x < 256]).decode("utf-8", errors="ignore").strip("\x00 ")
            if got == label: ex += 1
            if len(samples) < 3: samples.append({"want": label, "got": got})
        out[mod] = {"n": len(items), "exact": round(ex / max(1, len(items)), 4), "samples": samples}
    out["mean_exact"] = round(sum(out[k]["exact"] for k in ("music", "video", "image")) / 3, 4)
    return out


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE)
    train_items = load_items("train"); dev_items = load_items("dev")
    print("train_items", len(train_items), "dev_items", len(dev_items), "base_active", int(m.dyn_active.sum()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
    losses = []; t0 = time.time(); m.train()
    for step in range(1, STEPS + 1):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk, plen, label, mod = train_items[(step - 1) % len(train_items)]
        logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
        mask = torch.zeros_like(target, dtype=torch.bool); mask[plen - 1:] = True
        loss = F.cross_entropy(logits[mask], target[mask])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 300 == 0:
            print(f"step {step} loss {sum(losses[-300:])/300:.4f} active {int(m.dyn_active.sum())}", flush=True)
    m.eval()
    mm = eval_mm(m)
    text_ce = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "r2g_multimodal_label"}, NEW_CKPT)
    res = {"note": "R2g aligned multimodal label-window training; same NativeFieldDyn; label exact + text CE; no comments posted",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "steps": STEPS,
           "loss_first": round(losses[0], 4), "loss_last300": round(sum(losses[-300:]) / 300, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "multimodal": mm, "text_dev_ce": text_ce,
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
