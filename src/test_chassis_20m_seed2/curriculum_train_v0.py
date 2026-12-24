# -*- coding: utf-8 -*-
"""First formal-run scaffold: continue the 20M T3UQVec test-chassis body on the
existing multimodal v12/demo curriculum episodes. Saves a new checkpoint; does
not overwrite the baseline body. NOTE: this is the base multimodal run scaffold,
not yet the per-modality rule-field streams."""
import argparse, json, os, sys, time, torch
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"G:\DSH RUN\v41_nsml_min\_coop")
sys.path.insert(0, HERE)
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20263402)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "base_run_v0.pt"))
    ap.add_argument("--init", default=None, help="resume from a saved checkpoint")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    model = load_qvec(os.path.join(HERE, "body_seed20263402.pt")).to(dev)
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    model.train()
    opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "fast"], lr=2e-4)
    t0 = time.time(); hist = []
    for step in range(a.steps):
        ep = tr.build_unified(cards, step % 120, "A", a.seed, modality=step % 4, cls=step % 4)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        out = model.run(ep, "full", write_nsml=True)
        loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                + 2.0 * torch.nn.functional.cross_entropy(
                    out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        rec = {"step": step, "loss": round(float(loss.item()), 4),
               "class": float(out["class_logits"].argmax(-1) == ep["target_ids"][-1]),
               "mem": float(out["mem_logits"].argmax(-1) == ep["target_ids"][ep["mem_query_pos"]]),
               "nsml_count": int(model.nsml_count.item())}
        hist.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True)
    torch.save({"state_dict": model.state_dict(), "seed": a.seed, "steps": a.steps,
                "note": "base multimodal run v0; NOT rule-field streams; NOT factory"},
               a.out)
    res = {"note": "20M T3UQVec base run scaffold on existing v12 multimodal episodes; not per-modality rule-field training; not factory",
           "steps": a.steps, "out": os.path.relpath(a.out, HERE), "history": hist,
           "elapsed_s": round(time.time() - t0, 1),
           "nsml_count": int(model.nsml_count.item())}
    open(os.path.join(HERE, "curriculum_train_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
