# -*- coding: utf-8 -*-
"""native_r3_replay.py: R3 forgetting/replay test on SAME NativeFieldDyn.
Same new read-only Bili/NetEase material as R1, but mixed with old text train replay; compare text dev CE
against the no-replay R1 checkpoint (ckpt_other_media) and base (cycle2). No comments posted."""
import json, os, sys, time, random
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T
import native_r2_exams_controls as R2

OUT = os.path.join(HERE, "native_r3_replay_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r3_replay", "seed20261221_replay.pt")
STEPS, CHUNK, SEED = 600, 64, 20261221


def new_material_seqs():
    import re
    seqs = []
    bili = os.path.join(HERE, "bili_readonly_corpus_20261221.jsonl")
    if os.path.exists(bili):
        for line in open(bili, encoding="utf-8"):
            if not line.strip(): continue
            r = json.loads(line)
            for s in (r.get("title"), r.get("desc")):
                if s:
                    b = list(str(s).encode("utf-8"))[:128]; seqs.append([N.TAG_TEXT] + b + [N.EOS])
            for c in r.get("comments", []):
                b = list(str(c.get("text", "")).encode("utf-8"))[:128]
                if b: seqs.append([N.TAG_TEXT] + b + [N.EOS])
    frames = os.path.join(HERE, "bili_video_frames_20261221.json")
    if os.path.exists(frames):
        for r in json.load(open(frames, encoding="utf-8")):
            toks = []
            for fr in r.get("frames", []): toks += [int(t) & 255 for t in fr.get("tokens", [])]
            if toks: seqs.append([N.TAG_VIDEO] + toks + [N.EOS])
    netease = os.path.join(HERE, "netease_now_20261221.json")
    if os.path.exists(netease):
        n = json.load(open(netease, encoding="utf-8")); s = n.get("song", {})
        meta = "%s - %s" % (s.get("name") or n.get("title", ""), ", ".join(s.get("artists") or []))
        if meta:
            seqs.append([N.TAG_MUSIC] + list(meta.encode("utf-8"))[:128] + [N.EOS])
        for line in (n.get("lyrics") or "").splitlines():
            line = re.sub(r"^\[[^\]]+\]", "", line).strip()
            if line: seqs.append([N.TAG_MUSIC] + list(line.encode("utf-8"))[:128] + [N.EOS])
        for c in n.get("comments", []):
            b = list(str(c.get("text", "")).encode("utf-8"))[:128]
            if b: seqs.append([N.TAG_TEXT] + b + [N.EOS])
    return seqs


def replay_seqs():
    # old text train cards (not dev; no leakage)
    tag, fn = N.MOD["text"]
    cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
    out = []
    for c in cards:
        if c.get("split") != "train": continue
        b = list(c.get("text", "").encode("utf-8"))[:128]
        if b: out.append([tag] + b + [N.EOS])
    return out


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m, ck = T.load_dyn(T.BASE_CKPT)
    base_text_full = R2.text_ce(m, True, True)
    new = new_material_seqs(); rep = replay_seqs()
    seqs = new * 10 + rep
    data = torch.tensor([t for s in seqs for t in s], dtype=torch.long)
    print("new_seqs", len(new), "new_tokens", sum(len(s) for s in new),
          "replay_seqs", len(rep), "total_seqs", len(seqs), "total_tokens", len(data), flush=True)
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
    after_full = R2.text_ce(m, True, True)
    after_off = R2.text_ce(m, False, True)
    after_dynoff = R2.text_ce(m, True, False)
    after_both = R2.text_ce(m, False, False)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "new_bili_netease+old_text_replay"}, NEW_CKPT)
    res = {"note": "R3 replay: same new read-only Bili/NetEase material + old text train replay; base vs no-replay(R1) vs replay text dev CE; same car",
           "base_checkpoint": T.BASE_CKPT, "no_replay_checkpoint": os.path.join(HERE, "ckpt_other_media", "seed20261221_trained.pt"),
           "replay_checkpoint": NEW_CKPT, "new_seqs": len(new), "new_tokens": sum(len(s) for s in new),
           "replay_seqs": len(rep), "steps": STEPS,
           "loss_first": round(losses[0], 4), "loss_last200": round(sum(losses[-200:]) / 200, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1),
           "text_dev_ce": {"base_full": base_text_full, "replay_full": after_full, "replay_memoff": after_off,
                           "replay_dynoff": after_dynoff, "replay_both_off": after_both,
                           "r1_no_replay_full": 5.0997, "r1_no_replay_both_off": 3.1055},
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
