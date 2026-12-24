# -*- coding: utf-8 -*-
"""native_r4_scaled.py: R4 first scale step — same NSML·模态 architecture, width D128→D256
(roughly 2x width / ~4x GRU compute) trained on same R3 recipe (new read-only Bili/NetEase + text replay);
evaluate text CE + three exams. One seed; no comment writes."""
import json, os, sys, time, random, math
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import native_unified_small as N
import native_three_exams as E
import native_r2_exams_controls as R2
import native_r3_replay as R3

OUT = os.path.join(HERE, "native_r4_scaled_results.json")
NEW_CKPT = os.path.join(HERE, "ckpt_r4_scale", "seed20261221_trained.pt")
V = N.V; D = 256; CONTEXT = 64; CHUNK = 64; STEPS = 600; SEED = 20261221; LR = 1e-3
H0, HMIN, GROW_N, PRUNE_N = 32, 16, 2, 1
GROW_ERR, PRUNE_ERR = 2.0, 1.6


class ScaledFieldDyn(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.gru = nn.GRU(D, D, batch_first=True)
        self.dyn_in = nn.Parameter(torch.randn(H0, D) * 0.02)
        self.dyn_out = nn.Parameter(torch.randn(D, H0) * 0.02)
        self.head = nn.Linear(D, V)
        self.register_buffer("field_ids", torch.zeros(0, dtype=torch.long))
        self.register_buffer("dyn_active", torch.ones(H0, dtype=torch.bool))
        self.register_buffer("dyn_usage", torch.zeros(H0))
        self.register_buffer("dyn_step", torch.zeros(1, dtype=torch.long))
        self.grow_events = 0; self.prune_events = 0; self.param_version = 0

    def _ctx(self, mem_on=True):
        if not mem_on: return torch.zeros(0, dtype=torch.long)
        return self.field_ids[-CONTEXT:] if self.field_ids.numel() else torch.zeros(0, dtype=torch.long)

    def memorize(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long)
        self.field_ids = torch.cat([self.field_ids, ids], 0)
        return int(self.field_ids.numel())

    def clear_memory(self): self.field_ids = torch.zeros(0, dtype=torch.long)

    def _op(self, inp):
        h, _ = self.gru(self.embed(inp)[None])
        pre = h[0] @ self.dyn_in.t()
        act = F.relu(pre) * self.dyn_active.float()
        if self.training:
            with torch.no_grad():
                self.dyn_usage.mul_(0.95).add_(act.detach().abs().mean(dim=0) * 0.05)
        h2 = h + (act @ self.dyn_out.t())[None]
        return self.head(h2[0])

    def _plastic_update(self, err):
        if not self.training: return
        self.dyn_step += 1
        active = int(self.dyn_active.sum().item()); step = int(self.dyn_step.item())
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
        self.field_ids = torch.cat([self.field_ids, chunk_ids.detach()], 0)
        inp = torch.cat([prev, chunk_ids[:-1]], 0)
        logits = self._op(inp)[-len(chunk_ids) + 1:]
        target = chunk_ids[1:]
        with torch.no_grad(): err = float(F.cross_entropy(logits, target))
        self._plastic_update(err)
        return logits, target

    def eval_chunk(self, chunk_ids, mem_on=True):
        prev = self._ctx(mem_on).clone()
        inp = torch.cat([prev, chunk_ids[:-1]], 0)
        logits = self._op(inp)[-len(chunk_ids) + 1:]
        return logits, chunk_ids[1:]


def eval_mm(m):
    out = {}
    for mod in ("music", "video", "image"):
        tag, fn = N.MOD[mod]
        cards = json.load(open(os.path.join(N.V12, fn), encoding="utf-8")).get("cards", [])
        items = [c for c in cards if c.get("split") == "dev"]
        ex = 0; samples = []
        for c in items:
            toks = [int(t) & 255 for t in c.get("tokens", [])]
            ids = E.gen_text(m, [tag] + toks + [N.EOS, N.TAG_TEXT], max_new=24)
            got = bytes([x for x in ids if 0 <= x < 256]).decode("utf-8", errors="ignore").strip("\x00 ")
            want = str(c.get("title", ""))
            if got == want: ex += 1
            if len(samples) < 2: samples.append({"want": want, "got": got})
        out[mod] = {"n": len(items), "exact": round(ex / max(1, len(items)), 4), "samples": samples}
    out["mean_exact"] = round(sum(out[k]["exact"] for k in ("music", "video", "image")) / 3, 4)
    return out


def main():
    torch.manual_seed(SEED); random.seed(SEED)
    m = ScaledFieldDyn()
    new = R3.new_material_seqs(); rep = R3.replay_seqs(); seqs = new * 10 + rep
    data = torch.tensor([t for s in seqs for t in s], dtype=torch.long)
    params = sum(p.numel() for p in m.parameters())
    print("scale D", D, "params", params, "new", len(new), "replay", len(rep), "tokens", len(data), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=LR); seen = m.param_version; pos = 0; losses = []; t0 = time.time(); m.train()
    for step in range(1, STEPS + 1):
        if pos + CHUNK > len(data): pos = 0; m.field_ids = torch.zeros(0, dtype=torch.long)
        chunk = data[pos:pos + CHUNK]; pos += CHUNK
        logits, target = m.train_chunk(chunk); loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if m.param_version != seen:
            opt = torch.optim.Adam(m.parameters(), lr=LR); seen = m.param_version
        losses.append(float(loss.detach()))
        if step % 200 == 0:
            print(f"step {step} loss {sum(losses[-200:])/200:.4f} active {int(m.dyn_active.sum())}", flush=True)
    m.eval()
    text_full = R2.text_ce(m, True, True); text_off = R2.text_ce(m, False, True)
    cat_p = [N.TAG_TEXT] + list("画猫".encode("utf-8")); sun_p = [N.TAG_TEXT] + list("这是太阳".encode("utf-8"))
    cat = E.bits_metrics(E.gen_bits(m, cat_p, 1024), E.img_bits(os.path.join(HERE, "asst_cat_crop.png")))
    sun = E.bits_metrics(E.gen_bits(m, sun_p, 1024), E.img_bits(os.path.join(HERE, "sun_emoji.png")))
    mm = eval_mm(m)
    os.makedirs(os.path.dirname(NEW_CKPT), exist_ok=True)
    torch.save({"seed": SEED, "model": m.state_dict(), "scale": "D256"}, NEW_CKPT)
    res = {"note": "R4 scale step D128->D256 (~4x GRU compute); same R3 new Bili/NetEase + text replay; 1 seed; no comment writes",
           "checkpoint": NEW_CKPT, "D": D, "params": params, "steps": STEPS, "tokens": len(data),
           "loss_first": round(losses[0], 4), "loss_last200": round(sum(losses[-200:]) / 200, 4),
           "active_neurons": int(m.dyn_active.sum()), "grow_events": m.grow_events, "prune_events": m.prune_events,
           "elapsed_s": round(time.time() - t0, 1), "text_dev_ce": {"full": text_full, "memoff": text_off},
           "cat": cat, "feeling_sun": sun, "multimodal": mm,
           "compare_D128_R3": {"cat": .5645, "sun": .3164, "mm": 0.0, "text_full": 1.9331},
           "read_only": True, "comments_posted": 0}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
