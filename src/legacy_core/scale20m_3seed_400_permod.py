# -*- coding: utf-8 -*-
"""Per-modality breakdown of 3-seed 400-step core qfix checkpoints (diagnostic)."""
import json, os, torch
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr
from t3u_qvec_v5 import load_qvec
import scale20m_3seed_compare as C

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_3seed_400_permod_results.json")


def main():
    N.D = 1280; torch.set_num_threads(6); dev = dml.device()
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for seed in C.SEEDS:
        p = os.path.join(HERE, f"scale20m_qfix_slotbias400_seed{seed}.pt")
        if not os.path.exists(p):
            print("MISSING", seed); continue
        model = load_qvec(p).to(dev); model.eval()
        mods = {}
        for m in range(4):
            norm = [tr.build_unified(cards, 8000 + i, "ABC"[i % 3], seed,
                                    modality=m, cls=i % 4) for i in range(16)]
            ow = C.overwrite_eps(cards, 10000 + m * 100, seed, 16) if False else None
            # per-modality overwrite: rebuild with modality=m
            ow = []
            for i in range(16):
                ep = tr.build_unified(cards, 10000 + m * 100 + i, "ABC"[i % 3], seed,
                                      modality=m, cls=i % 4)
                a, b = C.PAIRS[i % len(C.PAIRS)]
                wp = ep["write_positions"].tolist(); ids = ep["input_ids"]; tgt = ep["target_ids"]
                ka = int(ep["key_targets"][a]); oldv = int(ep["value_targets"][a]); newv = (oldv + 1) % 16
                ids[wp[b] - 2] = ka; ids[wp[b]] = tr.MEMORY_LO + newv
                ep["key_targets"][b] = ka; ep["value_targets"][b] = newv
                qpos = ep["mem_query_pos"]; ids[qpos] = ka; tgt[qpos] = tr.MEMORY_LO + newv
                ow.append((ep, oldv, newv))
            mods[str(m)] = {"normal": C.eval_normal(model, norm, dev),
                            "overwrite": C.eval_ow(model, ow, dev)}
        rows.append({"seed": seed, "modalities": mods})
        print("SEED", seed, mods, flush=True)
    res = {"note": "Diagnostic only: per-modality 3-seed 400-step core breakdown; no training; not qfix12/20M/assembly; no release",
           "rows": rows}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
