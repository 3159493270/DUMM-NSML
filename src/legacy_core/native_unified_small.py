# -*- coding: utf-8 -*-
"""native_unified_small.py: NativeFieldSmall v0.1 — one model, one internal token field, four modalities in one vocab.
All modalities encoded as token sequences (tag + bytes/tokens + EOS); field_ids buffer inside model; train loop and
prompt generation both append/read the same field. No external memory table/keys/values. Small GRU LM smoke test.
Pre-registered: DLMPA-NativeSmall-预注册-20261221.md. Not a large model / not AGI."""
import json, os, sys, math, time, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "native_unified_small_results.json")
V12 = os.path.join(ROOT, "教材", "扩展", "v12")
STEPS, CHUNK, CONTEXT, D, LR = 3000, 64, 64, 128, 1e-3
SEED = 20261221
TAG_IMAGE, TAG_MUSIC, TAG_VIDEO, TAG_TEXT, EOS = 256, 257, 258, 259, 260
V = 261
MOD = {"image": (TAG_IMAGE, "image_cards.json"), "music": (TAG_MUSIC, "music_cards.json"),
       "video": (TAG_VIDEO, "video_cards.json"), "text": (TAG_TEXT, "text_cards.json")}


def card_seq(mod):
    tag, fn = MOD[mod]
    cards = json.load(open(os.path.join(V12, fn), encoding="utf-8")).get("cards", [])
    out = []
    for c in cards:
        if c.get("split") != "train": continue
        if mod == "text":
            toks = list(c.get("text", "").encode("utf-8"))[:128]
        else:
            toks = [int(t) & 255 for t in c.get("tokens", [])]
        if toks: out.append([tag] + toks + [EOS])
    return out


def raw_materials_seqs():
    # add materials_v12 raw image/audio train tokens (read directly, no R10 import needed)
    import numpy as np, wave
    from PIL import Image
    seqs = []
    img_dir = os.path.join(ROOT, "materials_v12", "images")
    aud_dir = os.path.join(ROOT, "materials_v12", "audio")
    if os.path.isdir(img_dir):
        for fn in sorted(os.listdir(img_dir))[:60]:
            if not fn.endswith(".png"): continue
            a = np.asarray(Image.open(os.path.join(img_dir, fn)).convert("L"), dtype=np.float32) / 255.0
            p = a.reshape(4, 6, 4, 6); toks = []
            for r in range(4):
                for c in range(4):
                    q = p[r, :, c, :]; rs = float(np.std(q.mean(1))); cs = float(np.std(q.mean(0)))
                    o = 3 if (rs > .05 and cs > .05) else 1 if (rs > cs and rs > .05) else 2 if (cs > rs and cs > .05) else 0
                    toks.append(int(np.clip(round(float(q.mean()) * 15), 0, 15)) * 4 + o)
            seqs.append([TAG_IMAGE] + [t & 255 for t in toks] + [EOS])
    if os.path.isdir(aud_dir):
        for fn in sorted(os.listdir(aud_dir))[:60]:
            if not fn.endswith(".wav"): continue
            w = wave.open(os.path.join(aud_dir, fn), "rb"); n = w.getnframes(); raw = w.readframes(n); w.close()
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 125); toks = []
            for fr in x:
                sp = np.abs(np.fft.rfft(fr)); b = int(np.argmax(sp[1:])) if len(sp) > 1 else 0
                toks.append(64 + min(b, 61))
            seqs.append([TAG_MUSIC] + [t & 255 for t in toks] + [EOS])
    return seqs


class NativeFieldSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.gru = nn.GRU(D, D, batch_first=True)
        self.head = nn.Linear(D, V)
        self.register_buffer("field_ids", torch.zeros(0, dtype=torch.long))
    def _ctx(self):
        return self.field_ids[-CONTEXT:] if self.field_ids.numel() else torch.zeros(0, dtype=torch.long)
    def train_chunk(self, chunk_ids):
        prev = self._ctx().clone()
        self.field_ids = torch.cat([self.field_ids, chunk_ids.detach()], 0)  # write field inside model
        inp = torch.cat([prev, chunk_ids[:-1]], 0)
        h, _ = self.gru(self.embed(inp)[None])
        return self.head(h[0])[-len(chunk_ids) + 1:], chunk_ids[1:]
    def eval_chunk(self, chunk_ids):
        prev = self._ctx().clone()
        inp = torch.cat([prev, chunk_ids[:-1]], 0)
        h, _ = self.gru(self.embed(inp)[None])
        return self.head(h[0])[-len(chunk_ids) + 1:], chunk_ids[1:]
    def complete(self, prompt_ids, n=80, temp=0.8, gen=None):
        self.field_ids = torch.cat([self.field_ids, prompt_ids], 0)
        out = [int(x) for x in prompt_ids]
        with torch.no_grad():
            for _ in range(n):
                ctx = self._ctx()[-CONTEXT:]
                h, _ = self.gru(self.embed(ctx)[None])
                logits = self.head(h[0, -1]); nxt = int(torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=gen))
                self.field_ids = torch.cat([self.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
                out.append(nxt)
        return out


def build_train():
    seqs = []
    for m in ("image", "music", "video", "text"): seqs += card_seq(m)
    seqs += raw_materials_seqs()
    return seqs


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    train_seqs = build_train()
    train_tokens = sum(len(x) for x in train_seqs)
    dev_seqs = []
    for m in ("image", "music", "video", "text"):
        tag, fn = MOD[m]; cards = json.load(open(os.path.join(V12, fn), encoding="utf-8")).get("cards", [])
        for c in cards:
            if c.get("split") != "dev": continue
            toks = list(c.get("text", "").encode("utf-8"))[:128] if m == "text" else [int(t) & 255 for t in c.get("tokens", [])]
            if toks: dev_seqs.append([tag] + toks + [EOS])
    dev_tokens = sum(len(x) for x in dev_seqs)
    print("train_seqs", len(train_seqs), "train_tokens", train_tokens, "dev_seqs", len(dev_seqs), "dev_tokens", dev_tokens, flush=True)
    m = NativeFieldSmall(); opt = torch.optim.Adam(m.parameters(), lr=LR)
    # concatenate train stream with EOS boundaries; process 64-token chunks
    stream = []
    for s in train_seqs: stream += s
    data = torch.tensor(stream, dtype=torch.long)
    losses = []; pos = 0; t0 = time.time()
    for step in range(1, STEPS + 1):
        if pos + CHUNK > len(data):
            pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        logits, target = m.train_chunk(chunk)
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
        if step % 500 == 0:
            print(f"step {step} loss {sum(losses[-500:])/500:.4f} field {m.field_ids.numel()} sec {time.time()-t0:.1f}", flush=True)
    train_loss = sum(losses[-500:]) / 500
    # dev loss (no grad, reset field per dev stream)
    m.eval(); dev_losses = []
    with torch.no_grad():
        m.field_ids = torch.zeros(0, dtype=torch.long)
        for seq in dev_seqs:
            seq = torch.tensor(seq, dtype=torch.long)
            if len(seq) < 2: continue
            logits, target = m.eval_chunk(seq[:CHUNK]) if len(seq) > CHUNK else m.eval_chunk(seq)
            dev_losses.append(float(F.cross_entropy(logits, target)))
    dev_loss = sum(dev_losses) / len(dev_losses) if dev_losses else float("nan")
    # prompt generation in the same field (text tag + utf8 bytes)
    m.field_ids = torch.zeros(0, dtype=torch.long)
    prompt = [TAG_TEXT] + list("我们".encode("utf-8"))
    gen = torch.Generator().manual_seed(SEED + 7)
    ids = m.complete(torch.tensor(prompt, dtype=torch.long), n=80, temp=0.8, gen=gen)
    tag_pos = [i for i, x in enumerate(ids) if x == TAG_TEXT]
    raw = bytes([x for x in ids[len(prompt):] if 0 <= x < 256])
    sample = raw.decode("utf-8", errors="ignore")
    res = {"note": "NativeFieldSmall v0.1: one model, one internal field_ids token field, four modalities in one vocab; train/prompt append same field; no external memory table; GRU byte/token LM; smoke test",
           "pre_registration": "DLMPA-NativeSmall-预注册-20261221.md",
           "modalities": ["image", "music", "video", "text"],
           "vocab": V, "params": sum(p.numel() for p in m.parameters()),
           "train_seqs": len(train_seqs), "train_tokens": train_tokens,
           "dev_seqs": len(dev_seqs), "dev_tokens": dev_tokens,
           "steps": STEPS, "chunk": CHUNK, "context": CONTEXT,
           "first_loss": round(losses[0], 4), "last_500_avg_loss": round(train_loss, 4),
           "dev_avg_loss": round(dev_loss, 4) if dev_loss == dev_loss else None,
           "field_tokens": int(m.field_ids.numel()),
           "state_dict_has_field_ids": "field_ids" in m.state_dict(),
           "state_dict_field_shape": list(m.state_dict()["field_ids"].shape),
           "sample_prompt": "我们", "sample": sample,
           "elapsed_s": round(time.time() - t0, 1)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("modalities", "vocab", "params", "train_seqs", "train_tokens", "dev_seqs", "dev_tokens", "first_loss", "last_500_avg_loss", "dev_avg_loss", "field_tokens", "state_dict_has_field_ids", "elapsed_s", "sample")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
