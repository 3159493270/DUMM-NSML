# -*- coding: utf-8 -*-
"""l1_6p8m_probe.py: L1-a only — parameter count + one forward/backward benchmark
for candidate L1-NSML backbone (Transformer d256/6L/4H/FF1024 + MultiSlotReader).
NOT training / NOT L1 results / NOT a gate. CPU + optional DirectML attempt.
"""
import json, os, time, math
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "l1_6p8m_probe_results.json")
V = 4096
D = 256
LAYERS = 6
HEADS = 4
FF = 1024
SEQ = 256
BATCH = 2
K = 4


class L1Candidate(nn.Module):
    def __init__(self, vocab=V, d=D, layers=LAYERS, heads=HEADS, ff=FF, seq=SEQ):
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
        # NSML read interface (D-agnostic); imported lazily to avoid old D=128 class globals.
        try:
            from native_field_multikey import MultiSlotReader
            self.slot_reader = MultiSlotReader(d, key_len=K, score_scale=4.0)
        except Exception:
            self.slot_reader = None

    def forward(self, x, field_ids=None):
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.embed(x) + self.pos(pos)
        h = self.encoder(h)
        if self.slot_reader is not None and field_ids is not None and field_ids.numel() >= K + 1:
            read = self.slot_reader(h[:, -1, :], field_ids, self.embed, x[:, -1])
            h = h.clone()
            h[:, -1, :] = h[:, -1, :] + read
        h = self.ln(h)
        return self.head(h)


def bench(device_name, do_backward=True):
    model = L1Candidate()
    params = sum(p.numel() for p in model.parameters())
    dev = torch.device("cpu") if device_name == "cpu" else None
    if device_name == "dml":
        import torch_directml
        dev = torch_directml.device(0)
    model = model.to(dev)
    x = torch.randint(0, V, (BATCH, SEQ), dtype=torch.long, device=dev)
    field = torch.randint(0, V, (K + 1,), dtype=torch.long, device=dev)
    y = torch.randint(0, V, (BATCH, SEQ), dtype=torch.long, device=dev)
    if do_backward:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.time()
    logits = model(x, field)
    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
    if do_backward:
        opt.zero_grad(); loss.backward(); opt.step()
    dt = time.time() - t0
    return {"params": params, "backbone_params": params - (sum(p.numel() for p in model.slot_reader.parameters()) if model.slot_reader else 0),
            "slot_reader_params": (sum(p.numel() for p in model.slot_reader.parameters()) if model.slot_reader else 0),
            "device": device_name, "batch": BATCH, "seq": SEQ, "vocab": V, "time_s": round(dt, 3),
            "loss": round(float(loss.detach()), 4), "backward": bool(do_backward)}


def main():
    res = {"note": "L1-a probe only: param count + one step; NOT L1 training/result; V=4096 is a placeholder; data/wordpiece to be frozen",
           "config": {"V": V, "D": D, "layers": LAYERS, "heads": HEADS, "ff": FF, "seq": SEQ, "batch": BATCH, "key_len": K},
           "runs": {}}
    for dev in ("cpu",):
        try:
            res["runs"][dev] = bench(dev, True)
            print("RUN", dev, res["runs"][dev], flush=True)
        except Exception as e:
            res["runs"][dev] = {"error": repr(e)}
    try:
        res["runs"]["dml"] = bench("dml", True)
        print("RUN dml", res["runs"]["dml"], flush=True)
    except Exception as e:
        res["runs"]["dml"] = {"error": repr(e)}
        print("DML_ERROR", repr(e), flush=True)
    p = res["runs"].get("cpu", {}).get("params")
    res["param_target_6p8m_pct"] = round((p / 6_800_000 - 1) * 100, 2) if p else None
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("PARAM_PCT", res["param_target_6p8m_pct"], flush=True)


if __name__ == "__main__":
    main()
