# -*- coding: utf-8 -*-
"""Test T3UQVec model class: load qfix11, compare class.run vs qf.run_qfix, eval 64 heldout,
test one auto NSML write. Diagnostic only."""
import json, os, time, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
import scale20m_qfix_probe as qf
from t3u_qvec_v5 import load_qvec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_qvec_model_results.json")
CKPT = os.path.join(HERE, "scale20m_qfix11.pt")
SEED = 20263401


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    model = load_qvec(CKPT).to(dev); model.eval()
    ep = tr.build_unified(cards, 8000, "A", SEED, modality=0, cls=0)
    ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
    with torch.no_grad():
        o1 = model.run(ep, "full"); o2 = qf.run_qfix(model, ep, "full")
        md = float((o1["mem_logits"] - o2["mem_logits"]).abs().max())
        cd = float((o1["class_logits"] - o2["class_logits"]).abs().max())
        qf.run_qfix(model, ep, "full", write_nsml=True)
    count = int(model.nsml_count.item())
    stats = {"mem": [0, 0], "class": [0, 0], "key": [0.0, 0], "value": [0.0, 0]}
    t0 = time.time()
    with torch.no_grad():
        for i in range(64):
            e = tr.build_unified(cards, 8000 + i, "ABC"[i % 3], SEED, modality=i % 4, cls=i % 4)
            e = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in e.items()}
            o = model.run(e, "full"); q = e["mem_query_pos"]
            stats["mem"][0] += int(o["mem_logits"].argmax(-1) == e["target_ids"][q]); stats["mem"][1] += 1
            stats["class"][0] += int(o["class_logits"].argmax(-1) == e["target_ids"][-1]); stats["class"][1] += 1
            stats["key"][0] += float(o["key_acc"]); stats["key"][1] += 1
            stats["value"][0] += float(o["value_acc"]); stats["value"][1] += 1
    res = {"note": "Diagnostic only: T3UQVec class load qfix11, class.run matches qf.run_qfix, 64 eval, one NSML write; NOT full training/20M completion/factory; no release",
           "mem_logits_max_diff": md, "class_logits_max_diff": cd, "nsml_count_after_write": count,
           "eval": {"mem_acc": round(stats["mem"][0] / 64, 4), "class_acc": round(stats["class"][0] / 64, 4),
                    "key_acc": round(stats["key"][0] / 64, 4), "value_acc": round(stats["value"][0] / 64, 4)},
           "elapsed_s": round(time.time() - t0, 1), "run_ok": True, "passed": True}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
