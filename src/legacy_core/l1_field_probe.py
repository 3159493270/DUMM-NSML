# -*- coding: utf-8 -*-
"""l1_field_probe.py: L1-b candidate with a general full-field token reader.
Not training / not L1 result. Last-token prediction shape probe only.
"""
import json, os, time, math
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "l1_field_probe_results.json")
V = 261; D = 300; LAYERS = 6; HEADS = 4; FF = 1200; MAXSEQ = 256


class FieldTokenReader(nn.Module):
    """Cross-attend from last hidden to ALL field tokens (not slot pairs)."""
    def __init__(self, d=D, heads=HEADS):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.heads = heads
        self.scale = math.sqrt(d // heads)

    def forward(self, h, field_emb):
        # h: [B,D] query; field_emb: [B,N,D] (same field per batch here)
        B, Dd = h.shape
        H = self.heads; dh = Dd // H
        q = self.q(h).view(B, H, dh)
        k = self.k(field_emb).view(B, field_emb.size(1), H, dh).permute(0, 2, 1, 3)
        v = self.v(field_emb).view(B, field_emb.size(1), H, dh).permute(0, 2, 1, 3)
        scores = torch.matmul(q.unsqueeze(2), k.transpose(-2, -1)).squeeze(2) / self.scale  # [B,H,N]
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn.unsqueeze(2), v).squeeze(2).reshape(B, Dd)
        return self.out(out)


class L1FieldCandidate(nn.Module):
    def __init__(self, vocab=V, d=D, layers=LAYERS, heads=HEADS, ff=FF, seq=MAXSEQ):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ff,
                                           dropout=0.0, batch_first=True, activation="gelu",
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.field_reader = FieldTokenReader(d, heads)

    def forward(self, x, field_ids=None, use_pos_query=False):
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.encoder(self.embed(x) + self.pos(pos))
        if self.field_reader is not None and field_ids is not None and field_ids.numel() > 0:
            if field_ids.dim() == 1:
                field_emb = self.embed(field_ids).unsqueeze(0).expand(B, -1, -1)
            else:
                field_emb = self.embed(field_ids)
            N = field_emb.size(1)
            field_emb = field_emb + self.pos(torch.arange(N, device=field_emb.device))[None, :, :]
            qvec = self.pos(x[:, 0]) if use_pos_query else h[:, -1, :]
            last = h[:, -1, :] + self.field_reader(qvec, field_emb)
            h = torch.cat([h[:, :-1, :], last.unsqueeze(1)], dim=1)
        h = self.ln(h)
        return self.head(h)


def main():
    res = {"note": "L1-b field-reader shape probe only; not training/result; V=261 real token ids",
           "config": {"V": V, "D": D, "layers": LAYERS, "heads": HEADS, "ff": FF, "seq": MAXSEQ, "batch": 2},
           "runs": {}}
    for devname in ("cpu", "dml"):
        try:
            if devname == "cpu": dev = torch.device("cpu")
            else:
                import torch_directml
                dev = torch_directml.device(0)
            m = L1FieldCandidate().to(dev); m.train()
            x = torch.randint(0, V, (2, 250), device=dev)
            field = torch.randint(0, V, (250,), device=dev)
            y = torch.randint(0, V, (2,), device=dev)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            t0 = time.time()
            logits = m(x, field)
            loss = F.cross_entropy(logits[:, -1, :], y)
            opt.zero_grad(); loss.backward(); opt.step()
            res["runs"][devname] = {"ok": True, "params": sum(p.numel() for p in m.parameters()),
                                    "time_s": round(time.time() - t0, 3), "loss": round(float(loss.detach()), 4)}
            print(devname, res["runs"][devname], flush=True)
        except Exception as e:
            res["runs"][devname] = {"ok": False, "error": repr(e)}
            print(devname, "FAIL", repr(e), flush=True)
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
