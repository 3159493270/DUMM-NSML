# -*- coding: utf-8 -*-
"""native_unified_dyn.py: NativeFieldSmall v0.3 — dynamic neurons with NO HMAX upper limit inside the same model.
Real neuron parameter rows are appended on grow; error/usage-driven grow/prune inside train_chunk; active starts 32.
Unified field_ids; four modalities one vocab; 3 seeds; smoke test. Pre-registered: DLMPA-NativeDyn-预注册-20261221.md."""
import json, os, sys, time, math, random
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N

OUT = os.path.join(HERE, "native_unified_dyn_results.json")
SEEDS = [20261221, 20261222, 20261223]
STEPS, CHUNK, CONTEXT, D, LR = N.STEPS, N.CHUNK, N.CONTEXT, N.D, N.LR
H0, HMIN, GROW_N, PRUNE_N = 32, 16, 2, 1
GROW_ERR, PRUNE_ERR = 2.0, 1.6


class NativeFieldDyn(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(N.V, D)
        self.gru = nn.GRU(D, D, batch_first=True)
        # 无上限动态神经元库：真实参数随 grow 追加；不预留 HMAX
        self.dyn_in = nn.Parameter(torch.randn(H0, D) * 0.02)
        self.dyn_out = nn.Parameter(torch.randn(D, H0) * 0.02)
        self.head = nn.Linear(D, N.V)
        self.register_buffer("field_ids", torch.zeros(0, dtype=torch.long))
        self.register_buffer("dyn_active", torch.ones(H0, dtype=torch.bool))
        self.register_buffer("dyn_usage", torch.zeros(H0))
        self.register_buffer("dyn_step", torch.zeros(1, dtype=torch.long))
        self.grow_events = 0; self.prune_events = 0; self.param_version = 0
    def _ctx(self, mem_on=True):
        """内部统一 token 场的读门：mem_on=True 读场尾；False 清空读。"""
        if not mem_on:
            return torch.zeros(0, dtype=torch.long)
        return self.field_ids[-CONTEXT:] if self.field_ids.numel() else torch.zeros(0, dtype=torch.long)
    def memorize(self, ids):
        """R0：场内写记忆（写的是模型自己的 field_ids，不是外部 mem.write）。"""
        ids = torch.as_tensor(ids, dtype=torch.long)
        self.field_ids = torch.cat([self.field_ids, ids], 0)
        return int(self.field_ids.numel())
    def clear_memory(self):
        self.field_ids = torch.zeros(0, dtype=torch.long)
    def _op(self, inp):
        h, _ = self.gru(self.embed(inp)[None])                 # [1,L,D]
        pre = h[0] @ self.dyn_in.t()                            # [L,H] dynamic bank
        act = F.relu(pre) * self.dyn_active.float()             # dynamic neurons
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + (act @ self.dyn_out.t())[None]
        return self.head(h2[0])
    def _plastic_update(self, err):
        if not self.training: return
        self.dyn_step += 1
        active = int(self.dyn_active.sum().item())
        step = int(self.dyn_step.item())
        # 无上限：误差高就追加真实神经元参数（不检查/不存在 HMAX）
        if err > GROW_ERR and step % 10 == 0:
            k = GROW_N
            with torch.no_grad():
                ni = torch.randn(k, D, device=self.dyn_in.device) * 0.02
                no = torch.randn(D, k, device=self.dyn_out.device) * 0.02
                self.dyn_in = nn.Parameter(torch.cat([self.dyn_in.detach(), ni], 0))
                self.dyn_out = nn.Parameter(torch.cat([self.dyn_out.detach(), no], 1))
                self.dyn_active = torch.cat([self.dyn_active, torch.ones(k, dtype=torch.bool, device=self.dyn_active.device)])
                self.dyn_usage = torch.cat([self.dyn_usage, torch.zeros(k, device=self.dyn_usage.device)])
            self.grow_events += k; self.param_version += 1
        if err < PRUNE_ERR and active > HMIN and step % 100 == 0:
            idx = self.dyn_active.nonzero(as_tuple=False).flatten()
            if idx.numel() > HMIN:
                with torch.no_grad():
                    take = idx[torch.argsort(self.dyn_usage[idx])[:PRUNE_N]]
                    self.dyn_active[take] = False
                self.prune_events += int(take.numel())
    def train_chunk(self, chunk_ids):
        prev = self._ctx().clone()
        self.field_ids = torch.cat([self.field_ids, chunk_ids.detach()], 0)  # internal field write
        inp = torch.cat([prev, chunk_ids[:-1]], 0)
        logits = self._op(inp)[-len(chunk_ids) + 1:]
        target = chunk_ids[1:]
        with torch.no_grad():
            err = float(F.cross_entropy(logits, target))
        self._plastic_update(err)
        return logits, target
    def eval_chunk(self, chunk_ids, mem_on=True):
        prev = self._ctx(mem_on).clone()
        inp = torch.cat([prev, chunk_ids[:-1]], 0)
        logits = self._op(inp)[-len(chunk_ids) + 1:]
        return logits, chunk_ids[1:]
    def complete(self, prompt_ids, n=80, temp=0.8, gen=None):
        self.field_ids = torch.cat([self.field_ids, prompt_ids], 0)
        out = [int(x) for x in prompt_ids]
        with torch.no_grad():
            for _ in range(n):
                ctx = self._ctx()[-CONTEXT:]
                logits = self._op(ctx)[-1]
                nxt = int(torch.multinomial(torch.softmax(logits / temp, -1), 1, generator=gen))
                self.field_ids = torch.cat([self.field_ids, torch.tensor([nxt], dtype=torch.long)], 0)
                out.append(nxt)
        return out


def build_dev():
    dev = []
    for m in ("image", "music", "video", "text"):
        tag, fn = N.MOD[m]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        for c in cards:
            if c.get("split") != "dev": continue
            toks = list(c.get("text", "").encode("utf-8"))[:128] if m == "text" else [int(t) & 255 for t in c.get("tokens", [])]
            if toks: dev.append([tag] + toks + [N.EOS])
    return dev


def run_seed(seed, train_data, dev_seqs, device):
    torch.manual_seed(seed); random.seed(seed)
    m = NativeFieldDyn().to(device); opt = torch.optim.Adam(m.parameters(), lr=LR)
    seen_version = m.param_version
    pos = 0; losses = []; t0 = time.time()
    for step in range(1, STEPS + 1):
        if pos + CHUNK > len(train_data): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = train_data[pos:pos + CHUNK]; pos += CHUNK
        logits, target = m.train_chunk(chunk)
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen_version:
            opt = torch.optim.Adam(m.parameters(), lr=LR); seen_version = m.param_version
        losses.append(float(loss.detach()))
        if step % 1000 == 0:
            print(f"seed {seed} step {step} loss {sum(losses[-1000:])/1000:.4f} active {int(m.dyn_active.sum())} grow {m.grow_events} prune {m.prune_events} field {m.field_ids.numel()}", flush=True)
    train_loss = sum(losses[-500:]) / 500
    m.eval(); dev_losses = []
    with torch.no_grad():
        m.field_ids = torch.zeros(0, dtype=torch.long)
        for seq in dev_seqs:
            t = torch.tensor(seq, dtype=torch.long)
            if len(t) < 2: continue
            lg, tg = m.eval_chunk(t)
            dev_losses.append(float(F.cross_entropy(lg, tg)))
    dev_loss = sum(dev_losses) / len(dev_losses) if dev_losses else float("nan")
    m.field_ids = torch.zeros(0, dtype=torch.long)
    prompt = [N.TAG_TEXT] + list("我们".encode("utf-8"))
    gen = torch.Generator().manual_seed(seed + 7)
    ids = m.complete(torch.tensor(prompt, dtype=torch.long), n=80, temp=0.8, gen=gen)
    raw = bytes([int(x) for x in ids[len(prompt):] if 0 <= int(x) < 256])
    sample = raw.decode("utf-8", errors="ignore")
    active = int(m.dyn_active.sum().item())
    return {"seed": seed, "first_loss": round(losses[0], 4), "last_500_avg_loss": round(train_loss, 4),
            "dev_avg_loss": round(dev_loss, 4) if dev_loss == dev_loss else None,
            "active_neurons": active, "active_synapses": active * (2 * D),
            "no_upper_limit": True, "total_neurons_bank": int(m.dyn_in.shape[0]),
            "param_version": m.param_version, "final_params": sum(p.numel() for p in m.parameters()),
            "h0": H0, "grow_events": m.grow_events, "prune_events": m.prune_events,
            "field_tokens": int(m.field_ids.numel()), "state_dict_has_dyn_active": "dyn_active" in m.state_dict(),
            "state_dict_has_field_ids": "field_ids" in m.state_dict(),
            "sample": sample, "elapsed_s": round(time.time() - t0, 1)}


def main():
    device = torch.device("cpu")
    train_seqs = N.build_train(); train_tokens = sum(len(x) for x in train_seqs)
    train_data = torch.tensor([t for s in train_seqs for t in s], dtype=torch.long)
    dev_seqs = build_dev()
    print("train_tokens", train_tokens, "dev_seqs", len(dev_seqs), "steps", STEPS, flush=True)
    res = {"note": "NativeFieldSmall v0.3: dynamic neurons with NO HMAX upper limit; real neuron parameters appended on grow; grow/prune inside train_chunk; 4 modalities one vocab; 3 seeds; smoke test",
           "pre_registration": "DLMPA-NativeDyn-预注册-20261221.md",
           "modalities": ["image", "music", "video", "text"], "vocab": N.V,
           "params_initial": sum(p.numel() for p in NativeFieldDyn().parameters()),
           "train_tokens": train_tokens, "dev_seqs": len(dev_seqs),
           "no_upper_limit": True, "h0": H0, "steps": STEPS, "chunk": CHUNK,
           "runs": []}
    for s in SEEDS:
        r = run_seed(s, train_data, dev_seqs, device)
        res["runs"].append(r)
        print("DONE", s, {k: r[k] for k in ("last_500_avg_loss", "dev_avg_loss", "active_neurons", "grow_events", "prune_events")}, flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"params_initial": res["params_initial"], "train_tokens": train_tokens,
                                "no_upper_limit": True,
                                "runs": [{k: r[k] for k in ("seed", "first_loss", "last_500_avg_loss", "dev_avg_loss", "active_neurons", "total_neurons_bank", "active_synapses", "grow_events", "prune_events", "field_tokens", "state_dict_has_dyn_active", "final_params")} for r in res["runs"]]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
