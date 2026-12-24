# -*- coding: utf-8 -*-
"""All-six-course stream on the same 20M T3UQVec: image, music, math, language,
video, programming rule fields -> continuous native field encoders -> one
shared backbone -> one shared token head for world event output. No per-modality
head. 60-step scaffold; no heldout/counterfactual validation yet."""
import json, os, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\unified_token_field_v0")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
from t3u_qvec_v5 import load_qvec
from image_interaction_field_v1 import ImageInteractionField
from music_interaction_field_v1 import MusicInteractionField
from math_interaction_field_v1 import MathLogicField
from language_interaction_field_v1 import LanguageInteractionField
from video_interaction_field_v1 import VideoInteractionField
from programming_interaction_field_v1 import ProgrammingInteractionField

D = 1280


class ImageEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 4, stride=4), nn.ReLU(), nn.Conv2d(32, 64, 4, stride=4), nn.ReLU())
        self.proj = nn.Linear(64, D)
    def forward(self, o):
        return self.proj(self.conv(o).flatten(2).transpose(1, 2)[0])


class MusicEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 32, 31, stride=16, padding=15), nn.ReLU(),
                                  nn.Conv1d(32, 64, 15, stride=8, padding=7), nn.ReLU(), nn.AdaptiveAvgPool1d(4))
        self.proj = nn.Linear(64, D)
    def forward(self, w):
        return self.proj(self.conv(w)[0].transpose(0, 1))


class TextEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(128, D)
    def forward(self, text):
        ids = [ord(c) % 128 for c in str(text)] or [0]
        # fixed 4 native symbol tokens; pad/truncate. Avoid DML adaptive-pool
        # on a length-1 sequence (empty language text gave NaN in the GRU).
        ids = (ids + [0, 0, 0, 0])[:4]
        return self.emb(torch.tensor(ids, device=next(self.parameters()).device))  # [4,D]


class VideoEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 4, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(2))
        self.proj = nn.Linear(32, D)
    def forward(self, frames):
        xs = []
        for i in range(frames.shape[0]):
            x = torch.tensor(frames[i], dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(next(self.parameters()).device) / 255.0
            xs.append(self.conv(x).flatten(2))                 # [1,32,4]
        x = torch.stack(xs).mean(0)                            # [1,32,4]
        return self.proj(x[0].transpose(0, 1))                 # [4,D]


def main(steps=60):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    encs = {"image": ImageEnc().to(dev), "music": MusicEnc().to(dev),
            "math": TextEnc().to(dev), "language": TextEnc().to(dev),
            "video": VideoEnc().to(dev), "programming": TextEnc().to(dev)}
    # NaN isolation: first run freezes symbol embeddings for math/language/programming
    # (their gradients were the only new thing between math and the first NaN).
    for k in ("math", "language", "programming"):
        for p in encs[k].parameters():
            p.requires_grad_(False)
    act_emb = nn.Embedding(8, D).to(dev)
    opt = torch.optim.Adam(list(model.parameters()) + [p for e in encs.values() for p in e.parameters()] +
                           list(act_emb.parameters()), lr=1e-4)
    fields = {
        "image": ImageInteractionField(seed=1), "music": MusicInteractionField(),
        "math": MathLogicField(), "language": LanguageInteractionField(),
        "video": VideoInteractionField(), "programming": ProgrammingInteractionField(),
    }
    math_actions = [("set_operand", 0, 7), ("set_operator", 0, "+"), ("apply",), ("undo",), ("toggle_carry",), ("toggle_assoc",)]
    lang_actions = [("add_stroke", "h1"), ("append_char", "我"), ("append_char", "是"), ("append_char", "人"), ("delete_char", 0), ("swap_chars", 0, 1)]
    prog_actions = [("step",), ("set_variable", "a", 5), ("change_operator", 2, "*"), ("branch", True), ("step",), ("reset",)]
    EVENT_ID = {}; hist = []; counts = {k: 0 for k in fields}; t0 = time.time()
    order = list(fields.keys())
    for step in range(steps):
        name = order[step % len(order)]; c = counts[name]; counts[name] += 1
        f = fields[name]
        if name == "image":
            a = c % 5; obs, event, _ = f.step(a); fe = encs[name](torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0)
        elif name == "music":
            a = c % 6; obs, event, _ = f.step(a); fe = encs[name](torch.tensor(obs, dtype=torch.float32).view(1, 1, -1).to(dev))
        elif name == "math":
            a = c % len(math_actions); obs, event, _ = f.step(math_actions[a]); fe = encs[name]("".join(obs))
        elif name == "language":
            a = c % len(lang_actions); obs, event, _ = f.step(lang_actions[a]); fe = encs[name](obs["text"])
        elif name == "video":
            a = c % 6; obs, event, _ = f.step(a); fe = encs[name](obs)
        else:
            a = c % len(prog_actions); obs, event, _ = f.step(prog_actions[a]); fe = encs[name](obs)
        if event not in EVENT_ID:
            EVENT_ID[event] = 400 + len(EVENT_ID)
        ae = act_emb(torch.tensor([a], device=dev)); embs = torch.cat([fe, ae], dim=0); L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev); pos = torch.arange(L, device=dev)
        h = model.backbone_h(ids, types, pos, type_zero=False, field_embs=embs)
        logits = model.head(h[-1].unsqueeze(0)); target = torch.tensor([EVENT_ID[event]], dtype=torch.long, device=dev)
        loss = F.cross_entropy(logits, target); opt.zero_grad(); loss.backward()
        if step < 8:
            g_bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            e_bad = {k: [n for n, p in v.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] for k, v in encs.items()}
            print("DEBUG", step, name, "g_bad", g_bad[:3], "enc_bad", {k: x[:2] for k, x in e_bad.items() if x}, flush=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step < 8:
            p_bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
            print("DEBUG_PARAM", step, name, p_bad[:3], flush=True)
        pred = int(logits.argmax(-1).item()); hist.append({"step": step, "project": name, "event": event, "event_id": EVENT_ID[event], "loss": round(float(loss.item()), 4), "match": pred == EVENT_ID[event]})
        print(json.dumps(hist[-1], ensure_ascii=False), flush=True)
    torch.save({"model": model.state_dict(), "encs": {k: v.state_dict() for k, v in encs.items()}, "act_emb": act_emb.state_dict()}, os.path.join(HERE, "runs", "multiproject_all_v1.pt"))
    res = {"note": "all-six-course same-20M continuous field scaffold; shared backbone/head; no heldout/counterfactual validation yet",
           "steps": steps, "train_match_mean": round(float(np.mean([x["match"] for x in hist])), 4),
           "history": hist, "elapsed_s": round(time.time() - t0, 1),
           "encoder_params": {k: sum(p.numel() for p in v.parameters()) for k, v in encs.items()}}
    open(os.path.join(HERE, "multimodal_project_train_all_v1_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "train_match_mean", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
