# -*- coding: utf-8 -*-
"""All-six non-token evaluation (fresh fields = heldout states).
Targets are next-observation continuous embeddings (mean); no event/labels.
Reports per-field correct-action MSE, current-embedding baseline, no-action
MSE and same-state two-action prediction difference."""
import json, os, sys, time, copy
import torch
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
N_PER = 12


def main():
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    ck = torch.load(os.path.join(HERE, "runs", "all_six_pair_v0.pt"), map_location="cpu")
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    model.load_state_dict(ck["model"], strict=False); model.eval()
    encs = {"image": ImageEnc().to(dev), "music": MusicEnc().to(dev),
            "math": TextEnc().to(dev), "language": TextEnc().to(dev),
            "video": VideoEnc().to(dev), "programming": TextEnc().to(dev)}
    for k, e in encs.items():
        e.load_state_dict(ck["encs"][k]); e.eval()
    act_emb = nn.Embedding(8, D).to(dev) if False else None
    act_emb = torch.nn.Embedding(8, D).to(dev); act_emb.load_state_dict(ck["act_emb"]); act_emb.eval()
    head = torch.nn.Linear(D, D).to(dev); head.load_state_dict(ck["pred_head"]); head.eval()
    fields = {"image": ImageInteractionField(seed=42), "music": MusicInteractionField(),
              "math": MathLogicField(), "language": LanguageInteractionField(),
              "video": VideoInteractionField(seed=42), "programming": ProgrammingInteractionField()}
    math_actions = [("set_operand", 0, 7), ("set_operator", 0, "+"), ("apply",), ("undo",),
                    ("toggle_carry",), ("toggle_assoc",)]
    lang_actions = [("add_stroke", "h1"), ("append_char", "我"), ("append_char", "是"),
                    ("append_char", "人"), ("delete_char", 0), ("swap_chars", 0, 1)]
    prog_actions = [("step",), ("set_variable", "a", 5), ("change_operator", 2, "*"),
                    ("branch", True), ("step",), ("reset",)]

    def encode(name, obs):
        with torch.no_grad():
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
        ae = act_emb(torch.tensor([ai], device=dev)) if ai is not None else torch.zeros(1, D, device=dev)
        embs = torch.cat([ae, fe0], dim=0); L = embs.shape[0]  # action first
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        return head(h[1:])  # state tokens after action

    rng = np.random.default_rng(777); rows = {}
    with torch.no_grad():
        for name, f in fields.items():
            n_actions = 5 if name == "image" else (6 if name in ("music", "video") else 6)
            act_list = None
            if name == "math": act_list = math_actions
            elif name == "language": act_list = lang_actions
            elif name == "programming": act_list = prog_actions
            model_ms = []; base_ms = []; none_ms = []; cf_ms = []
            for i in range(N_PER):
                snap = f.snapshot(); obs0 = f.obs(); fe0 = encode(name, obs0)
                a = int(rng.integers(0, n_actions)); b = int(rng.integers(0, n_actions))
                if b == a: b = (a + 1) % n_actions
                def act_obj(idx):
                    if act_list is not None: return act_list[idx]
                    return idx
                f.restore(snap); obs1, _, _ = f.step(act_obj(a)); t1 = encode(name, obs1)
                f.restore(snap); obs2, _, _ = f.step(act_obj(b)); t2 = encode(name, obs2)
                f.restore(snap)
                p1 = predict(fe0, a); p2 = predict(fe0, b); p0 = predict(fe0, None)
                model_ms.append(float(F.mse_loss(p1, t1).item()))
                base_ms.append(float(F.mse_loss(fe0, t1).item()))
                none_ms.append(float(F.mse_loss(p0, t1).item()))
                cf_ms.append(float(F.mse_loss(p1, p2).item()))
                f.step(act_obj(a))
            rows[name] = {"n_states": N_PER, "model_mse": round(float(np.mean(model_ms)), 6),
                          "baseline_current_embedding_mse": round(float(np.mean(base_ms)), 6),
                          "no_action_mse": round(float(np.mean(none_ms)), 6),
                          "two_action_pred_diff": round(float(np.mean(cf_ms)), 6)}
    res = {"note": "all-six action-pair counterfactual trained model; fresh-field heldout; target per-token next-observation embedding; not 相元",
           "per_project": rows}
    open(os.path.join(HERE, "all_six_pair_eval_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
