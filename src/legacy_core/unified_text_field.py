# -*- coding: utf-8 -*-
"""unified_text_field.py: feed local text corpus into a character-level Unified TokenField LM.
Internal field_ids buffer (model state, grows, no external mem.write); same vocabulary for input/context/output.
Pre-registered: DLMPA-TextFeed-预注册-20261221.md. Small char LM; not a large model / AGI."""
import json, os, sys, random, time, math
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "unified_text_field_results.json")
STEPS, CHUNK, CONTEXT = 4000, 64, 64
D, LR = 128, 1e-3
SEED = 20261221
TEXT_CARDS = os.path.join(ROOT, "教材", "扩展", "v12", "text_cards.json")
DOC_DIR = r"G:\_memory\文档"
MEM_DIR = os.path.join(os.path.expanduser("~"), ".dsh", "memory", "topics")


def load_corpus():
    parts = []
    if os.path.exists(TEXT_CARDS):
        for c in json.load(open(TEXT_CARDS, encoding="utf-8")).get("cards", []):
            t = c.get("text")
            if t: parts.append(t)
    for root in (DOC_DIR, MEM_DIR):
        if not os.path.isdir(root): continue
        for dp, _, fs in os.walk(root):
            for fn in fs:
                if not fn.lower().endswith((".md", ".txt")): continue
                try:
                    with open(os.path.join(dp, fn), encoding="utf-8", errors="ignore") as f:
                        parts.append(f.read())
                except Exception:
                    pass
    return "\n".join(parts)


class UnifiedTextFieldLM(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.gru = nn.GRU(D, D, batch_first=True)
        self.head = nn.Linear(D, V)
        self.register_buffer("field_ids", torch.zeros(0, dtype=torch.long))
    def _ctx(self):
        return self.field_ids[-CONTEXT:] if self.field_ids.numel() > 0 else torch.zeros(0, dtype=torch.long)
    def train_chunk(self, chunk_ids):
        # 写：把当前字符块追加进模型内部场（forward 内完成）
        prev = self._ctx().clone()
        self.field_ids = torch.cat([self.field_ids, chunk_ids.detach()], 0)
        inp = torch.cat([prev, chunk_ids[:-1]], 0)
        if inp.numel() == 0: return None
        x = self.embed(inp)[None]
        h, _ = self.gru(x)
        logits = self.head(h[0])[-len(chunk_ids) + 1:]
        return logits, chunk_ids[1:]
    def complete(self, prompt_ids, n=120, temp=0.8, gen=None):
        # 生成：从内部场读，输出 token 写回内部场
        self.field_ids = torch.cat([self.field_ids, prompt_ids], 0)
        out = [int(x) for x in prompt_ids]
        with torch.no_grad():
            for _ in range(n):
                ctx = self._ctx()[-CONTEXT:]
                x = self.embed(ctx)[None]
                h, _ = self.gru(x)
                logits = self.head(h[0, -1])
                probs = torch.softmax(logits / temp, dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=gen))
                self.field_ids = torch.cat([self.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
                out.append(nxt)
        return out


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    corpus = load_corpus()
    chars = sorted(set(corpus)); stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in corpus], dtype=torch.long)
    V = len(chars)
    print("corpus_chars", len(corpus), "V", V, "device cpu", flush=True)
    m = UnifiedTextFieldLM(V)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    start = 0; pos = 0; t0 = time.time(); losses = []
    # sequential stream; 4000 steps of 64 chars
    for step in range(1, STEPS + 1):
        if pos + CHUNK > len(data): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        out = m.train_chunk(chunk)
        if out is None: continue
        logits, target = out
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach()))
        if step % 500 == 0:
            print(f"step {step} loss {sum(losses[-500:])/500:.4f} field {m.field_ids.numel()} sec {time.time()-t0:.1f}", flush=True)
    final_loss = sum(losses[-500:]) / 500
    # generate from a small prompt present in corpus
    prompt_s = "我们"
    prompt = [stoi[c] for c in prompt_s if c in stoi]
    gen = torch.Generator().manual_seed(SEED + 1)
    out_ids = m.complete(torch.tensor(prompt, dtype=torch.long), n=120, temp=0.8, gen=gen)
    sample = "".join(itos[int(i)] for i in out_ids)
    res = {"note": "character-level Unified TokenField LM; local text corpus; field_ids inside model (state_dict); no external mem.write; 4000 steps; small prototype",
           "pre_registration": "DLMPA-TextFeed-预注册-20261221.md",
           "corpus_chars": len(corpus), "vocab": V, "steps": STEPS, "chunk": CHUNK, "context": CONTEXT,
           "params": sum(p.numel() for p in m.parameters()),
           "first_loss": round(losses[0], 4), "last_500_avg_loss": round(final_loss, 4),
           "perplexity_last500": round(math.exp(min(final_loss, 10)), 2),
           "field_tokens": int(m.field_ids.numel()), "state_dict_has_field_ids": "field_ids" in m.state_dict(),
           "state_dict_field_shape": list(m.state_dict()["field_ids"].shape),
           "sample_prompt": prompt_s, "sample": sample, "elapsed_s": round(time.time()-t0, 1)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("corpus_chars", "vocab", "params", "first_loss", "last_500_avg_loss", "perplexity_last500", "field_tokens", "state_dict_has_field_ids", "elapsed_s", "sample")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
