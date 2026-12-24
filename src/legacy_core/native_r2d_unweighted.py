# -*- coding: utf-8 -*-
"""native_r2d_unweighted.py: R2d follow-up — unweighted bit CE, prompt-heavy aligned chunks,
same NativeFieldDyn; re-test cat/sun/text. No comments posted."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r2d_unweighted_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2d_unweighted", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r2c_aligned", "seed20261221_trained.pt")
CHUNK, SEED = 64, 20261221


def pchunk(prompt, bits):
    k = CHUNK - len(prompt); return prompt + [int(x) for x in bits[:k]], len(prompt)


def wnds(bits, stride=16):
    return [list(bits[i:i + CHUNK]) for i in range(0, len(bits) - CHUNK, stride)]


def text_stream():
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
    cp = [N.TAG_TEXT] + list("画猫".encode("utf-8"))
    sp = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cb = E.img_bits(os.path.join(HERE, "asst_cat_crop.png"))
    sb = E.img_bits(os.path.join(HERE, "sun_emoji.png"))
    c_chunk, c_plen = pchunk(cp, cb); s_chunk, s_plen = pchunk(sp, sb)
    items = [(c_chunk, c_plen)] * 200 + [(w, 0) for w in wnds(cb)] * 2 + \
            [(s_chunk, s_plen)] * 200 + [(w, 0) for w in wnds(sb)] * 2
    print("items", len(items), "base_active", int(m.dyn_active.sum()), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
    losses = []; t0 = time.time(); m.train()
    for step in range(1, 1201):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk, plen = items[(step - 1) % len(items)]
        logits, target = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
        mask = torch.zeros_like(target, dtype=torch.bool)
        if plen > 0: mask[plen - 1:] = True
        else: mask[:] = True
        loss = F.cross_entropy(logits[mask][:, :2], target[mask])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 300 == 0:
            print(f"step {step} loss {sum(losses[-300:])/300:.4f} active {int(m.dyn_active.sum())}", flush=True)
    m.eval()
    cat1 = E.bits_metrics(E.gen_bits(m, cp, 1024), cb); sun1 = E.bits_metrics(E.gen_bits(m, sp, 1024), sb)
    cat1["baseline_majority_zero_acc"] = round(float((cb == 0).mean()), 4)
    sun1["baseline_majority_zero_acc"] = round(float((sb == 0).mean()), 4)
    print("after exam", "cat", cat1, "sun", sun1, flush=True)
    # text replay 250 steps
    data = torch.tensor(text_stream(), dtype=torch.long); m.field_ids = torch.zeros(0, dtype=torch.long)
    opt2 = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; pos = 0; rl = []; m.train()
    for step in range(1, 251):
        if pos + CHUNK > len(data): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        lg, tg = m.train_chunk(chunk); loss = F.cross_entropy(lg, tg)
        opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt2.step()
        if m.param_version != seen:
            opt2 = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        rl.append(float(loss.detach()))
    m.eval()
    cat2 = E.bits_metrics(E.gen_bits(m, cp, 1024), cb); sun2 = E.bits_metrics(E.gen_bits(m, sp, 1024), sb)
    cat2["baseline_majority_zero_acc"] = round(float((cb == 0).mean()), 4)
    sun2["baseline_majority_zero_acc"] = round(float((sb == 0).mean()), 4)
    text_ce = R2.text_ce(m, True, True)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "r2d_unweighted_promptheavy"}, NEW_CKPT)
    res = {"note": "R2d unweighted bit CE + prompt-heavy aligned chunks + text replay; same NativeFieldDyn; no comments posted",
           "base_checkpoint": BASE, "new_checkpoint": NEW_CKPT, "exam_steps": 1200, "replay_steps": 250,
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
