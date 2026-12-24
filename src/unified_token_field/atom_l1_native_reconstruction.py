# -*- coding: utf-8 -*-
"""L1 partial: native raw->code->raw reconstruction audit from existing real
k-means codebook results (no retraining); frozen codebook; partial only."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
THRESH = {"image": .010, "video": .010, "audio": .13}


def main():
    base = json.load(open(os.path.join(HERE, "native_vq_real_results.json"), encoding="utf-8"))
    vid = json.load(open(os.path.join(HERE, "native_vq_real_video_results.json"), encoding="utf-8"))
    v12 = json.load(open(os.path.join(HERE, "field_v12_results.json"), encoding="utf-8"))
    rows = {
        "image": {"holdout_mse": base["image"]["holdout_mse"], "source": base["image"]["source"], "threshold": THRESH["image"]},
        "video": {"holdout_mse": vid["video"]["holdout_mse"], "source": vid["video"]["holdout_source"], "threshold": THRESH["video"]},
        "audio_music_k16": {"holdout_mse": base["audio"]["holdout_mse"], "source": base["audio"]["source"], "threshold": THRESH["audio"]},
    }
    for r in rows.values():
        r["pass"] = bool(r["holdout_mse"] <= r["threshold"])
    res = {
        "prereg": "atom_l1_native_reconstruction_preregistration.md",
        "schema": "atom-l1-native-reconstruction-v1",
        "status": "L1 native partial audit only; frozen k-means; not learned end-to-end encoder; no release",
        "rows": rows,
        "preview_k32_audio": {"holdout_mse": v12.get("audio_codebook_k32", {}).get("holdout_mse"),
                              "threshold": THRESH["audio"],
                              "pass": bool((v12.get("audio_codebook_k32", {}).get("holdout_mse") or 99) <= THRESH["audio"]),
                              "note": "v12 preview audio K=32 holdout .241008 is above .13; not passed"},
        "native_partial_passed": bool(all(r["pass"] for r in rows.values())),
        "full_native_passed": False,
        "scope": "raw->code->raw reconstruction for image/video/audio_music with frozen K=16 k-means; not raw->atom semantics, not graphic, not preview audio K=32, not learned encoder",
    }
    open(os.path.join(HERE, "atom_l1_native_reconstruction_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
