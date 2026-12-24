# -*- coding: utf-8 -*-
"""native_r2t_image_labels.py: R2t — image-only aligned label training + image stop head,
to test whether image short labels can get open exact > 0 on R2p checkpoint.
No comment writes."""
import json, os, sys, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2
import native_r2g_multimodal_label as G
import native_r2q_stop_head as Q

OUT = os.path.join(HERE, "native_r2t_image_labels_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r2t_image", "seed20261221_trained.pt")
BASE = os.path.join(HERE, "ckpt_r2p_eos", "seed20261221_trained.pt")
STEPS, SEED = 800, 20261221
EOS_W = 20.0


def old_text_chunks():
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    stream = []
    for c in cards:
        if c.get("split") != "train": continue
        stream += [tag] + list(c.get("text", "").encode("utf-8"))[:128] + [N.EOS]
    return [stream[i:i + 64] for i in range(0, len(stream) - 64, 64)]


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, _ = T.load_dyn(BASE); m.train()
    items = [it for it in G.load_items("train") if it[3] == "image"]
    text_items = old_text_chunks(); cw = torch.ones(N.V); cw[N.EOS] = EOS_W
    opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version; losses = []
    for step in range(1, STEPS + 1):
        m.field_ids = torch.zeros(0, dtype=torch.long)
        if step % 6 == 0:
            chunk = text_items[(step // 6) % len(text_items)]
            lg, tg = m.train_chunk(torch.tensor(chunk, dtype=torch.long)); loss = F.cross_entropy(lg, tg)
        else:
            chunk, plen, label, mod = items[(step - 1) % len(items)]
            lg, tg = m.train_chunk(torch.tensor(chunk, dtype=torch.long))
            mask = torch.zeros_like(tg, dtype=torch.bool); mask[plen - 1:] = True
            loss = F.cross_entropy(lg[mask], tg[mask], weight=cw)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen: opt = torch.optim.Adam(m.parameters(), lr=N.LR); seen = m.param_version
        losses.append(float(loss.detach()))
    m.eval(); head = Q.train_stop_head(m, items)
    tag, fn = N.MOD["image"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    dev = [c for c in cards if c.get("split") == "dev"]
    res = {"note": "R2t image-only label training + image stop head on R2p; open image exact; no comments posted",
           "checkpoint": NEW_CKPT, "steps": STEPS, "loss_last100": round(sum(losses[-100:]) / 100, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "thresholds": {}}
    for thr in (0.2, 0.3, 0.5, 0.7, 0.9):
        ex = 0; samples = []
        for c in dev:
            want = str(c.get("title", "")); toks = [int(t) & 255 for t in c.get("tokens", [])]
            tok_len = max(0, 64 - 4 - len(list(want.encode("utf-8"))))
            prompt = [tag] + (toks[-tok_len:] if tok_len else []) + [N.EOS, N.TAG_TEXT]
            got = Q.gen_stop(m, head, prompt, 48, thr)
            if got == want: ex += 1
            if len(samples) < 4: samples.append({"want": want, "got": got})
        res["thresholds"][str(thr)] = {"exact": round(ex / max(1, len(dev)), 4), "samples": samples}
        print(thr, res["thresholds"][str(thr)], flush=True)
    res["text_dev_ce"] = R2.text_ce(m, True, True); res["read_only"] = True; res["comments_posted"] = 0
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True); torch.save({"seed": SEED, "model": m.state_dict()}, NEW_CKPT)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
