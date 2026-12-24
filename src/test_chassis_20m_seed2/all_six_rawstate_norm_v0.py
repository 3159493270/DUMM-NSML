# -*- coding: utf-8 -*-
"""All-six SAME-20M prototype with raw numeric STATE-FEEDBACK targets (no event
tokens, no language labels, no embedding-MSE target).  Handcrafted 16-dim raw
state summary per field is a diagnostic target, not 相元."""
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
from multimodal_project_train_all_v1 import ImageEnc, MusicEnc, TextEnc, VideoEnc
from image_interaction_field_v1 import ImageInteractionField
from music_interaction_field_v1 import MusicInteractionField
from math_interaction_field_v1 import MathLogicField
from language_interaction_field_v1 import LanguageInteractionField
from video_interaction_field_v1 import VideoInteractionField
from programming_interaction_field_v1 import ProgrammingInteractionField
D = 1280
SHAPES = ["circle", "square", "triangle"]


def state16(name, f):
    d = f.info(); v = np.zeros(16, dtype=np.float32)
    if name == "image":
        v[0:3] = np.array(d["color"], dtype=np.float32) / 255.0
        v[3:5] = np.array(d["pos"], dtype=np.float32) / 4.0
        v[5] = float(bool(d["occluded"]))
        v[6 + SHAPES.index(d["shape"])] = 1.0
    elif name == "music":
        v[0] = d["base_hz"] / 1000.0; v[1] = d["frequency_hz"] / 1000.0
        v[2] = d["octave"] / 4.0; v[3] = d["detune_cents"] / 200.0
        v[4] = d["semitone"] / 12.0; v[5] = float(bool(d["beat_on"]))
        v[6] = d["beat_hz"] / 16.0
    elif name == "math":
        v[0:3] = np.array(d["operands"], dtype=np.float32) / 9.0
        for i, op in enumerate(d["operators"][:2]):
            v[3 + i] = {"+": 1.0, "-": -1.0, "*": 2.0}.get(op, 0.0) / 2.0
        v[5] = float(bool(d["carry"])); v[6] = 1.0 if d["assoc"] == "right" else 0.0
        v[7] = (-1 if d.get("result") is None else d["result"]) / 9.0
        v[8] = d.get("undo_depth", 0) / 5.0
    elif name == "language":
        raw = d.get("text", {}).get("raw", "")
        v[0] = len(raw) / 16.0; v[1] = d.get("glyph", {}).get("stroke_count", 0) / 16.0
        v[2] = len(d.get("text", {}).get("categories", [])) / 10.0
        g = d.get("grammar", {})
        v[3] = float(bool(g.get("is_sentence"))); v[4] = float(bool(g.get("is_phrase")))
    elif name == "video":
        v[0] = d.get("shot", 0) / 8.0; v[1] = d.get("frame_idx", 0) / 16.0
        v[2:4] = np.array(d.get("pos", [0, 0]), dtype=np.float32) / 16.0
        v[4] = float(bool(d.get("frozen"))); v[5] = float(bool(d.get("occluded")))
        fb = d.get("feedback", {}); v[6] = (fb.get("frame_delta") or 0.0) / 32.0
        v[7] = (fb.get("motion_px") or 0.0) / 32.0
    else:
        v[0] = d.get("pc", 0) / 16.0; v[1] = d.get("line_count", 0) / 16.0
        vs = d.get("vars", {}); v[2] = len(vs) / 8.0
        v[3] = sum(abs(float(x)) for x in vs.values() if isinstance(x, (int, float))) / 32.0
    return np.tanh(v)  # bound unbounded state features (undo_depth/categories)


def act_obj(name, i):
    if name == "math":
        return [("set_operand", 0, 7), ("set_operator", 0, "+"), ("apply",), ("undo",), ("toggle_carry",), ("toggle_assoc",)][i]
    if name == "language":
        return [("add_stroke", "h1"), ("append_char", "我"), ("append_char", "是"), ("append_char", "人"), ("delete_char", 0), ("swap_chars", 0, 1)][i]
    if name == "programming":
        return [("step",), ("set_variable", "a", 5), ("change_operator", 2, "*"), ("branch", True), ("step",), ("reset",)][i]
    return i


def n_actions(name):
    return 5 if name == "image" else 6


def make_fields(seed_img=1, seed_vid=1):
    return {"image": ImageInteractionField(seed=seed_img), "music": MusicInteractionField(),
            "math": MathLogicField(), "language": LanguageInteractionField(),
            "video": VideoInteractionField(seed=seed_vid), "programming": ProgrammingInteractionField()}


def main(steps=300):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    encs = {"image": ImageEnc().to(dev), "music": MusicEnc().to(dev),
            "math": TextEnc().to(dev), "language": TextEnc().to(dev),
            "video": VideoEnc().to(dev), "programming": TextEnc().to(dev)}
    act_emb = nn.Embedding(8, D).to(dev); pred_head = nn.Linear(D, 16).to(dev)
    params = list(model.parameters()) + [p for e in encs.values() for p in e.parameters()] + \
             list(act_emb.parameters()) + list(pred_head.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    fields = make_fields()

    def encode(name, obs):
        if name == "image":
            return encs[name](torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0)
        if name == "music":
            return encs[name](torch.tensor(obs, dtype=torch.float32).view(1, 1, -1).to(dev))
        if name == "math":
            return encs[name]("".join(map(str, obs)))
        if name == "language":
            return encs[name](obs["text"])
        if name == "video":
            return encs[name](obs)
        return encs[name](obs)

    def predict(fe0, ai):
        ae = act_emb(torch.tensor([ai], device=dev))
        embs = torch.cat([ae, fe0], dim=0); L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        return 2.0 * torch.tanh(pred_head(h[-1]))  # bounded raw-state output

    order = list(fields.keys()); counts = {k: 0 for k in fields}; hist = []; t0 = time.time()
    for step in range(steps):
        name = order[step % len(order)]; c = counts[name]; counts[name] += 1
        f = fields[name]; st0 = state16(name, f); fe0 = encode(name, f.obs())
        a = c % n_actions(name); f.step(act_obj(name, a)); st1 = state16(name, f)
        pred = predict(fe0, a); target = torch.tensor(st1, dtype=torch.float32, device=dev)
        loss = F.mse_loss(pred, target)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        rec = {"step": step, "project": name, "loss": round(float(loss.item()), 6)}
        hist.append(rec)
        if step < 6 or step % 50 == 0:
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    # fresh-field heldout evaluation
    model.eval()
    for e in encs.values(): e.eval()
    hfields = make_fields(seed_img=42, seed_vid=42); rng = np.random.default_rng(777); per = {}
    with torch.no_grad():
        for name, f in hfields.items():
            mod = []; base = []; none = []; cf = []
            n = n_actions(name)
            for i in range(12):
                snap = f.snapshot(); fe0 = encode(name, f.obs()); st0 = state16(name, f)
                a = int(rng.integers(0, n)); b = (a + 1) % n
                f.restore(snap); f.step(act_obj(name, a)); st1 = state16(name, f); t1 = torch.tensor(st1, dtype=torch.float32, device=dev)
                p1 = predict(fe0, a); p0 = pred_head(model.backbone_h(torch.zeros(6, device=dev).long(), torch.zeros(6, device=dev).long(), torch.arange(6, device=dev), field_embs=torch.cat([torch.zeros(1, D, device=dev), fe0], 0))[0]) if False else None
                base.append(float(F.mse_loss(torch.tensor(st0, dtype=torch.float32, device=dev), t1).item()))
                mod.append(float(F.mse_loss(p1, t1).item()))
                f.restore(snap); f.step(act_obj(name, b)); f.restore(snap); f.step(act_obj(name, a))
            per[name] = {"model_mse": round(float(np.mean(mod)), 6),
                         "baseline_current_state_mse": round(float(np.mean(base)), 6)}
    res = {"note": "all-six same-20M raw-state 16-dim target, tanh-normalized target, bounded output; no event/language labels; not 相元",
           "steps": steps, "train_mse_mean": round(float(np.mean([x["loss"] for x in hist])), 6),
           "steps_per_project": counts, "heldout_per_project": per,
           "elapsed_s": round(time.time() - t0, 1), "history": hist}
    torch.save({"model": model.state_dict(), "encs": {k: v.state_dict() for k, v in encs.items()},
                "act_emb": act_emb.state_dict(), "pred_head": pred_head.state_dict()},
               os.path.join(HERE, "runs", "all_six_rawstate_norm_v0.pt"))
    open(os.path.join(HERE, "all_six_rawstate_norm_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "train_mse_mean", "steps_per_project", "heldout_per_project", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
