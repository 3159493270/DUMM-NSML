# -*- coding: utf-8 -*-
"""native_r2b_prompt_window.py: R2b targeted teaching — prompt-window chunks for cat/sun
(so every prompt-aligned chunk starts with the exam prompt) + old text replay, on SAME NativeFieldDyn.
Re-test cat/sun; no comment writes."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r2b_prompt_window_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2b_prompt", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r3_replay", "seed20261221_replay.pt")  # text-preserved start
STEPS, CHUNK, SEED = 800, 64, 20261221


def prompt_chunks(prompt, bits, rep=80):
    k = CHUNK - len(prompt)
    assert k > 0
    c = prompt + [int(x) for x in bits[:k]]
    return [c] * rep


def bit_windows(bits, rep=3, stride=16):
    out = []
    for i in range(0, len(bits) - CHUNK, stride):
        out += [list(bits[i:i + CHUNK])] * rep
    return out


def text_chunks(max_chunks=250):
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    stream = []
    for c in cards:
        if c.get("split") != "train": continue
        stream += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    out = []
    for i in range(0, min(len(stream), max_chunks * CHUNK), CHUNK):
        c = stream[i:i + CHUNK]
        if len(c) == CHUNK: out.append(c)
    return out


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, ck = T.load_dyn(BASE)
    cat_p = [N.TAG_TEXT] + list("画猫".encode("utf-8"))
    sun_p = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cat_bits = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sun_bits = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    chunks = (prompt_chunks(cat_p, cat_bits, 80) + bit_windows(cat_bits, 3) +
              prompt_chunks(sun_p, sun_bits, 80) + bit_windows(sun_bits, 3) +
              text_chunks(200))
    data = torch.tensor([t for c in chunks for t in c], dtype=torch.long)
    print("chunks", len(chunks), "tokens", len(data), "base_active", int(m.dyn_active.sum()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
    pos = 0; losses = []; t0 = time.time(); m.train()
    for step in range(1, STEPS + 1):
        if pos + CHUNK > len(data):
            pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        logits, target = m.train_chunk(chunk)
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 200 == 0:
            print(f"step {step} loss {sum(losses[-200:])/200:.4f} active {int(m.dyn_active.sum())}", flush=True)
    m.eval()
    cat_pred = E.gen_bits(m, cat_p, 1024)
    sun_pred = E.gen_bits(m, sun_p, 1024)
    cat = E.bits_metrics(cat_pred, cat_bits); sun = E.bits_metrics(sun_pred, sun_bits)
    cat["baseline_majority_zero_acc"] = round(float((cat_bits == 0).mean()), 4)
    sun["baseline_majority_zero_acc"] = round(float((sun_bits == 0).mean()), 4)
    text_ce = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "prompt_window_cat_sun+text_replay"}, NEW_CKPT)
    res = {"note": "R2b prompt-window teaching (cat/sun) + old text replay on same NativeFieldDyn; base R3 checkpoint; no comment writes",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "steps": STEPS, "chunks": len(chunks), "tokens": len(data),
           "loss_first": round(losses[0], 4), "loss_last200": round(sum(losses[-200:]) / 200, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "cat": cat, "feeling_sun": sun, "text_dev_ce": text_ce,
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
