# -*- coding: utf-8 -*-
"""native_r2c_aligned_window.py: R2c aligned prompt-window training with field reset per chunk +
class-balanced bit loss for cat/sun, then old text replay; same NativeFieldDyn. Re-test cat/sun/text."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r2c_aligned_window_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2c_aligned", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r3_replay", "seed20261221_replay.pt")
CHUNK, SEED = 64, 20261221


def bit_weights(bits):
    bits = list(map(int, bits)); n = len(bits); n0 = sum(1 for x in bits if x == 0); n1 = n - n0
    return torch.tensor([n / max(1, 2 * n0), n / max(1, 2 * n1)], dtype=torch.float32)


def prompt_chunk(prompt, bits):
    k = CHUNK - len(prompt); c = prompt + [int(x) for x in bits[:k]]; return c, len(prompt)


def windows(bits, stride=16):
    out = []
    for i in range(0, len(bits) - CHUNK, stride): out.append(list(bits[i:i + CHUNK]))
    return out


def old_text_stream():
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    s = []
    for c in cards:
        if c.get("split") != "train": continue
        s += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    return s


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE)
    cat_p = [N.TAG_TEXT] + list("画猫".encode("utf-8"))
    sun_p = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cat_b = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sun_b = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    cw, sw = bit_weights(cat_b), bit_weights(sun_b)
    # each item: (chunk, prompt_len_or_0, weights)
    items = []
    c_chunk, c_plen = prompt_chunk(cat_p, cat_b); s_chunk, s_plen = prompt_chunk(sun_p, sun_b)
    items += [(c_chunk, c_plen, cw)] * 100 + [(list(w), 0, cw) for w in windows(cat_b, 16)] * 3
    items += [(s_chunk, s_plen, sw)] * 100 + [(list(w), 0, sw) for w in windows(sun_b, 16)] * 3
    print("exam items", len(items), "active", int(m.dyn_active.sum()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
    losses = []; t0 = time.time(); m.train()
    for step in range(1, 901):
        m.field_ids = torch.zeros(0, dtype=torch.long)   # aligned: no prior field context per exam chunk
        chunk, plen, w = items[(step - 1) % len(items)]
        logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
        mask = torch.zeros_like(target, dtype=torch.bool)
        if plen > 0: mask[plen - 1:] = True
        else: mask[:] = True
        loss = F.cross_entropy(logits[mask][:, :2], target[mask], weight=w)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 300 == 0:
            print(f"exam step {step} loss {sum(losses[-300:])/300:.4f} active {int(m.dyn_active.sum())}", flush=True)
    m.eval()
    cat1 = E.bits_metrics(E.gen_bits(m, cat_p, 1024), cat_b)
    sun1 = E.bits_metrics(E.gen_bits(m, sun_p, 1024), sun_b)
    cat1["baseline_majority_zero_acc"] = round(float((cat_b == 0).mean()), 4)
    sun1["baseline_majority_zero_acc"] = round(float((sun_b == 0).mean()), 4)
    print("after exam", "cat", cat1, "sun", sun1, flush=True)
    # text replay 300 steps (standard stream, field context on)
    stream = old_text_stream(); data = torch.tensor(stream, dtype=torch.long)
    m.field_ids = torch.zeros(0, dtype=torch.long)
    opt2 = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; pos = 0; rl = []; m.train()
    for step in range(1, 301):
        if pos + CHUNK > len(data):
            pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        lg, tg = m.train_chunk(chunk); loss = F.cross_entropy(lg, tg)
        opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt2.step()
        if m.param_version != seen:
            opt2 = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        rl.append(float(loss.detach()))
    m.eval()
    cat2 = E.bits_metrics(E.gen_bits(m, cat_p, 1024), cat_b)
    sun2 = E.bits_metrics(E.gen_bits(m, sun_p, 1024), sun_b)
    cat2["baseline_majority_zero_acc"] = round(float((cat_b == 0).mean()), 4)
    sun2["baseline_majority_zero_acc"] = round(float((sun_b == 0).mean()), 4)
    text_ce = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "aligned_prompt_window+replay"}, NEW_CKPT)
    res = {"note": "R2c aligned prompt-window + field reset per chunk + class-balanced bit loss + text replay; same NativeFieldDyn; no comments posted",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "exam_steps": 900, "replay_steps": 300,
           "exam_loss_first": round(losses[0], 4), "exam_loss_last300": round(sum(losses[-300:]) / 300, 4),
           "replay_loss_last100": round(sum(rl[-100:]) / 100, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "cat_after_exam": cat1, "sun_after_exam": sun1,
           "cat_after_replay": cat2, "sun_after_replay": sun2, "text_dev_ce": text_ce,
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
