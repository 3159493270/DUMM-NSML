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

    def next_pair(name, c):
        f = fields[name]
        obs0 = f.obs()
        if name == "image":
            a = c % 5; obs1, ev, _ = f.step(a)
        elif name == "music":
            a = c % 6; obs1, ev, _ = f.step(a)
        elif name == "math":
            a = c % len(math_actions); obs1, ev, _ = f.step(math_actions[a])
        elif name == "language":
            a = c % len(lang_actions); obs1, ev, _ = f.step(lang_actions[a])
        elif name == "video":
            a = c % 6; obs1, ev, _ = f.step(a)
        else:
            a = c % len(prog_actions); obs1, ev, _ = f.step(prog_actions[a])
        return obs0, obs1, a, ev

    order = list(fields.keys()); counts = {k: 0 for k in fields}; hist = []; t0 = time.time()
    for step in range(steps):
        name = order[step % len(order)]; c = counts[name]; counts[name] += 1
        obs0, obs1, a, ev = next_pair(name, c)
        fe0 = encode(name, obs0); fe1 = encode(name, obs1)
        ae = act_emb(torch.tensor([a], device=dev))
        embs = torch.cat([ae, fe0], dim=0); L = embs.shape[0]  # action FIRST so causal GRU lets state tokens see it
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        pred = pred_head(h[1:])  # state-token outputs after action token
        loss = F.mse_loss(pred, fe1.detach())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        rec = {"step": step, "project": name, "loss": round(float(loss.item()), 6),
               "event_ignored": ev}
        hist.append(rec)
        if step < 6 or step % 30 == 0:
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    res = {"note": "all-six same-20M next-observation continuous-embedding target; NO event/language labels; prototype interface only; not 相元",
           "steps": steps, "train_mse_mean": round(float(np.mean([x["loss"] for x in hist])), 6),
           "steps_per_project": counts, "elapsed_s": round(time.time() - t0, 1), "history": hist}
    torch.save({"model": model.state_dict(), "encs": {k: v.state_dict() for k, v in encs.items()},
                "act_emb": act_emb.state_dict(), "pred_head": pred_head.state_dict()},
               os.path.join(HERE, "runs", "all_six_nontoken_v0.pt"))
    open(os.path.join(HERE, "all_six_nontoken_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({k: res[k] for k in ("steps", "train_mse_mean", "steps_per_project", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
