# -*- coding: utf-8 -*-
"""All-six parallel, SAME 20M: next-observation continuous-embedding target,
NOT event tokens / NOT language labels. One shared backbone, one shared D->D
predictor, six raw field encoders. Prototype interface only; not 相元 yet."""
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


def main(steps=120):
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    encs = {"image": ImageEnc().to(dev), "music": MusicEnc().to(dev),
            "math": TextEnc().to(dev), "language": TextEnc().to(dev),
            "video": VideoEnc().to(dev), "programming": TextEnc().to(dev)}
    act_emb = nn.Embedding(8, D).to(dev)
    pred_head = nn.Linear(D, D).to(dev)
    params = list(model.parameters()) + [p for e in encs.values() for p in e.parameters()] + \
             list(act_emb.parameters()) + list(pred_head.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    fields = {"image": ImageInteractionField(seed=1), "music": MusicInteractionField(),
              "math": MathLogicField(), "language": LanguageInteractionField(),
              "video": VideoInteractionField(), "programming": ProgrammingInteractionField()}
    math_actions = [("set_operand", 0, 7), ("set_operator", 0, "+"), ("apply",), ("undo",),
                    ("toggle_carry",), ("toggle_assoc",)]
    lang_actions = [("add_stroke", "h1"), ("append_char", "我"), ("append_char", "是"),
                    ("append_char", "人"), ("delete_char", 0), ("swap_chars", 0, 1)]
    prog_actions = [("step",), ("set_variable", "a", 5), ("change_operator", 2, "*"),
                    ("branch", True), ("step",), ("reset",)]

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

    def act_obj(name, idx):
        if name == "math": return math_actions[idx]
        if name == "language": return lang_actions[idx]
        if name == "programming": return prog_actions[idx]
        return idx

    def n_actions(name):
        return 5 if name == "image" else 6

    def predict(fe0, ai):
        ae = act_emb(torch.tensor([ai], device=dev))
        embs = torch.cat([ae, fe0], dim=0); L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        return pred_head(h[1:])

    def next_pair2(name, c):
        f = fields[name]; snap = f.snapshot(); obs0 = f.obs()
        a = c % n_actions(name); b = (a + 1) % n_actions(name)
        f.restore(snap); obs1a, ev, _ = f.step(act_obj(name, a))
        f.restore(snap); obs1b, _, _ = f.step(act_obj(name, b))
        f.restore(snap); f.step(act_obj(name, a))  # advance to action-a state
        return obs0, obs1a, obs1b, a, b, ev

    order = list(fields.keys()); counts = {k: 0 for k in fields}; hist = []; t0 = time.time()
    for step in range(steps):
        name = order[step % len(order)]; c = counts[name]; counts[name] += 1
        obs0, obs1a, obs1b, a, b, ev = next_pair2(name, c)
        fe0 = encode(name, obs0); ta = encode(name, obs1a).detach(); tb = encode(name, obs1b).detach()
        pa = predict(fe0, a); pb = predict(fe0, b)
        own_a = F.mse_loss(pa, ta); own_b = F.mse_loss(pb, tb)
        cross_a = F.mse_loss(pa, tb); cross_b = F.mse_loss(pb, ta)
        rank = F.relu(0.02 + own_a - cross_a) + F.relu(0.02 + own_b - cross_b)
        loss = own_a + own_b + 0.5 * rank
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        rec = {"step": step, "project": name, "loss": round(float(loss.item()), 6),
               "event_ignored": ev}
        hist.append(rec)
        if step < 6 or step % 30 == 0:
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    res = {"note": "all-six action-pair counterfactual loss on next-observation embeddings; action token FIRST; NO event/language labels; not 相元",
           "steps": steps, "train_mse_mean": round(float(np.mean([x["loss"] for x in hist])), 6),
           "steps_per_project": counts, "elapsed_s": round(time.time() - t0, 1), "history": hist}
    torch.save({"model": model.state_dict(), "encs": {k: v.state_dict() for k, v in encs.items()},
                "act_emb": act_emb.state_dict(), "pred_head": pred_head.state_dict()},
               os.path.join(HERE, "runs", "all_six_pair_v0.pt"))
    open(os.path.join(HERE, "all_six_pair_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "train_mse_mean", "steps_per_project", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
