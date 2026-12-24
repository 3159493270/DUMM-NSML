# -*- coding: utf-8 -*-
"""Bridge smoke: feed raw image-shape / music-octave rule tasks into the SAME
20M T3UQVec backbone via the existing vocabulary (byte/amplitude tokens) and
the existing class_head (first 2 of 4 classes). No new per-modality model/head.
This is an interface smoke, NOT a trained rule-field result."""
import json, os, sys, time, torch
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec
import image_shape_rule_v0 as img
import music_octave_field_v0 as mus

TAG_IMAGE, TAG_MUSIC, EOS = 256, 257, 260


def image_seq(rng):
    a, b, y = img.make_pair(rng, img.TRAIN_COLORS)
    def enc(x):
        z = x.reshape(8, 4, 8, 4, 3).mean((1, 3))
        return list(np.clip(z.reshape(-1) * 255, 0, 255).astype(int))
    return torch.tensor([TAG_IMAGE] + enc(a) + [TAG_IMAGE] + enc(b) + [EOS]), int(y)


def music_seq(rng):
    a, b, y = mus.make_pair(rng)
    def enc(w):
        z = w.reshape(16, -1).mean(1)
        return list(np.clip((z + 0.5) * 255, 0, 255).astype(int))
    return torch.tensor([TAG_MUSIC] + enc(a) + [TAG_MUSIC] + enc(b) + [EOS]), int(y)


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(20263402)
    hist = []; t0 = time.time()
    for step in range(10):
        task = step % 2
        seq, y = image_seq(rng) if task == 0 else music_seq(rng)
        ids = seq.to(dev); types = torch.zeros_like(ids); pos = torch.arange(ids.numel(), device=dev)
        h = model.backbone_h(ids, types, pos, type_zero=False)
        logits = model.class_head(h[-1].unsqueeze(0))[:, :2]
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([y], device=dev))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        rec = {"step": step, "task": "image" if task == 0 else "music", "len": int(ids.numel()),
               "label": y, "loss": round(float(loss.item()), 4),
               "pred": int(logits.argmax(-1).item())}
        hist.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True)
    torch.save({"state_dict": model.state_dict(), "note": "bridge smoke only; not rule-field training result"},
               os.path.join(HERE, "runs", "bridge_smoke_v0.pt"))
    res = {"note": "same-20M bridge interface smoke (raw image/music tokens + existing class_head); not trained result; not factory",
           "history": hist, "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "rule_stream_bridge_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
