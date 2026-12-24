# -*- coding: utf-8 -*-
"""相元试卷 v0 的 runner（state-summary 版，先跑通判卷；不是最终 raw 卷）。
六场 fresh fields；同一状态两动作；无 event token/语言标签；逐题 0/1。
题目答案先用 state16 原始状态摘要（不是 event），通过比较正确/无动作/错动作判卷。
"""
import json, os, sys, time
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
from all_six_rawstate_norm_v0 import state16, act_obj, n_actions, make_fields, ImageEnc, MusicEnc, TextEnc, VideoEnc, D
N_STATES = 10


def main():
    torch.set_num_threads(6); dev = dml.device(); N.D = 1280
    ck = torch.load(os.path.join(HERE, "runs", "all_six_rawstate_norm_v0.pt"), map_location="cpu")
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    model.load_state_dict(ck["model"], strict=False); model.eval()
    encs = {"image": ImageEnc().to(dev), "music": MusicEnc().to(dev),
            "math": TextEnc().to(dev), "language": TextEnc().to(dev),
            "video": VideoEnc().to(dev), "programming": TextEnc().to(dev)}
    for k, e in encs.items(): e.load_state_dict(ck["encs"][k]); e.eval()
    act_emb = torch.nn.Embedding(8, D).to(dev); act_emb.load_state_dict(ck["act_emb"]); act_emb.eval()
    head = torch.nn.Linear(D, 16).to(dev); head.load_state_dict(ck["pred_head"]); head.eval()
    fields = make_fields(seed_img=42, seed_vid=42)

    def encode(name, obs):
        with torch.no_grad():
            if name == "image":
                return encs[name](torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(dev) / 255.0)
            if name == "music":
                return encs[name](torch.tensor(obs, dtype=torch.float32).view(1, 1, -1).to(dev))
            if name == "math": return encs[name]("".join(map(str, obs)))
            if name == "language": return encs[name](obs["text"])
            if name == "video": return encs[name](obs)
            return encs[name](obs)

    def predict(fe0, ai):
        ae = act_emb(torch.tensor([ai], device=dev)) if ai is not None else torch.zeros(1, D, device=dev)
        embs = torch.cat([ae, fe0], dim=0); L = embs.shape[0]
        ids = torch.zeros(L, dtype=torch.long, device=dev); types = torch.zeros(L, dtype=torch.long, device=dev)
        h = model.backbone_h(ids, types, torch.arange(L, device=dev), type_zero=False, field_embs=embs)
        return 2.0 * torch.tanh(head(h[-1]))

    rng = np.random.default_rng(20261224); results = {}; t0 = time.time()
    for name, f in fields.items():
        rows = []
        with torch.no_grad():
            for qi in range(N_STATES):
                snap = f.snapshot(); fe0 = encode(name, f.obs())
                a = int(rng.integers(0, n_actions(name))); b = (a + 1) % n_actions(name)
                f.restore(snap); f.step(act_obj(name, a)); sa = state16(name, f)
                f.restore(snap); f.step(act_obj(name, b)); sb = state16(name, f)
                f.restore(snap); f.step(act_obj(name, a))  # advance state
                ta = torch.tensor(sa, dtype=torch.float32, device=dev)
                tb = torch.tensor(sb, dtype=torch.float32, device=dev)
                pa = predict(fe0, a); pb = predict(fe0, b); p0 = predict(fe0, None)
                ea = float(F.mse_loss(pa, ta)); eb = float(F.mse_loss(pb, tb))
                e0a = float(F.mse_loss(p0, ta)); e_ba = float(F.mse_loss(pb, ta))
                e0b = float(F.mse_loss(p0, tb)); e_ab = float(F.mse_loss(pa, tb))
                recog = ea < e0a and ea < e_ba
                cf_a = ea < e_ba
                cf_b = eb < e_ab
                rows.append({"q": qi, "action_a": a, "action_b": b,
                             "recognition_pass": bool(recog),
                             "counterfactual_pass": bool(cf_a and cf_b),
                             "negative_pass": bool(ea > e_ab and eb > e_ba) if False else None,
                             "mse_correct_a": round(ea, 6), "mse_no_action_a": round(e0a, 6),
                             "mse_wrong_action_a": round(e_ba, 6),
                             "mse_correct_b": round(eb, 6), "mse_no_action_b": round(e0b, 6),
                             "mse_wrong_action_b": round(e_ab, 6)})
        results[name] = {"n": N_STATES,
                         "recognition_pass": sum(1 for r in rows if r["recognition_pass"]),
                         "counterfactual_pass": sum(1 for r in rows if r["counterfactual_pass"]),
                         "rows": rows}
    out = {"exam": "XIANGYUAN_EXAM_v0 state-summary runner", "not_final": True,
           "note": "answers are 16-dim raw-state summary, not event/labels; per-question 0/1; not 相元 score",
           "per_course": results, "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "xiangyuan_exam_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: {"recognition_pass": v["recognition_pass"],
                          "counterfactual_pass": v["counterfactual_pass"], "n": v["n"]}
                      for k, v in results.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
