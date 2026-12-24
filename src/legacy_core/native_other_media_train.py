# -*- coding: utf-8 -*-
"""native_other_media_train.py: feed read-only Bilibili comments/video frames + NetEase current song lyrics/comments
into the SAME NativeFieldDyn; no comments posted anywhere; save checkpoint + report."""
import json, os, sys, time, random, re
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams_train as T

OUT = os.path.join(HERE, "native_other_media_train_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_other_media", "seed20261221_trained.pt")
BILI = os.path.join(HERE, "bili_readonly_corpus_20261221.jsonl")
FRAMES = os.path.join(HERE, "bili_video_frames_20261221.json")
NETEASE = os.path.join(HERE, "netease_now_20261221.json")
CHUNK, STEPS, SEED = 64, 600, 20261221


def text_seq(s, tag=N.TAG_TEXT, maxlen=128):
    b = list(str(s).encode("utf-8"))[:maxlen]
    return [tag] + b + [N.EOS] if b else None


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    seqs = []
    # Bilibili comments/title/desc (text)
    bili_n = 0
    if os.path.exists(BILI):
        for line in open(BILI, encoding="utf-8"):
            if not line.strip(): continue
            r = json.loads(line); bili_n += 1
            for s in (r.get("title"), r.get("desc")):
                q = text_seq(s) if s else None
                if q: seqs.append(q)
            for c in r.get("comments", []):
                q = text_seq(c.get("text", ""))
                if q: seqs.append(q)
    # Bilibili video frames (video tag + frame tokens)
    frame_n = 0
    if os.path.exists(FRAMES):
        for r in json.load(open(FRAMES, encoding="utf-8")):
            toks = []
            for fr in r.get("frames", []): toks += [int(t) & 255 for t in fr.get("tokens", [])]
            if toks:
                seqs.append([N.TAG_VIDEO] + toks + [N.EOS]); frame_n += 1
    # NetEase current song: lyric lines + comments + meta (music/text)
    net_n = 0; net = {}
    if os.path.exists(NETEASE):
        net = json.load(open(NETEASE, encoding="utf-8"))
        s = net.get("song", {})
        meta = "%s - %s" % (s.get("name") or net.get("title", ""), ", ".join(s.get("artists") or []))
        q = text_seq(meta, N.TAG_MUSIC)
        if q: seqs.append(q); net_n += 1
        for line in (net.get("lyrics") or "").splitlines():
            line = re.sub(r"^\[[^\]]+\]", "", line).strip()
            if not line: continue
            q = text_seq(line, N.TAG_MUSIC)
            if q: seqs.append(q); net_n += 1
        for c in net.get("comments", []):
            q = text_seq(c.get("text", ""))
            if q: seqs.append(q); net_n += 1
    data = torch.tensor([t for s in seqs for t in s], dtype=torch.long)
    print("seqs", len(seqs), "tokens", len(data), "bili_recs", bili_n, "video_seqs", frame_n, "netease_seqs", net_n, flush=True)
    m, ck = T.load_dyn(T.BASE_CKPT)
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
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "source": "bili_readonly+netease_now"}, NEW_CKPT)
    res = {"note": "READ-ONLY Bilibili comments/video frames + NetEase currently playing lyrics/comments fed to same NativeFieldDyn; no comments posted anywhere",
           "base_checkpoint": T.BASE_CKPT, "new_checkpoint": NEW_CKPT,
           "bili_recs": bili_n, "video_frame_seqs": frame_n, "netease_seqs": net_n,
           "netease_song": net.get("song") or {"title": net.get("title")},
           "seqs": len(seqs), "tokens": len(data), "steps": STEPS,
           "first_loss": round(losses[0], 4), "last_200_avg_loss": round(sum(losses[-200:]) / 200, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
