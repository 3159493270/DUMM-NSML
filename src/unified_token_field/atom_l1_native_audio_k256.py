# -*- coding: utf-8 -*-
"""L1 partial: preview audio K=256 k-means codebook reconstruction audit.
Frozen k-means; no neural encoder; no release."""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field_real_av_train import VIDEO_PATH, load_audio_11k
from native_vq_tokenizer import KMeansCodebook, audio_frames


def main():
    t0 = time.time()
    audio = load_audio_11k(VIDEO_PATH)
    af = audio_frames(audio, frame_len=110)
    split = int(len(af) * .8)
    cb = KMeansCodebook(k=256, seed=12).fit(af[:split])
    train_mse = cb.mse(af[:split]); hold_mse = cb.mse(af[split:])
    np.savez_compressed(os.path.join(HERE, "atom_l1_native_audio_k256_codebook.npz"), audio_codebook=cb.codebook)
    res = {"prereg": "atom_l1_native_audio_k256_preregistration.md",
           "source": VIDEO_PATH, "frames": len(af), "train_frames": split,
           "holdout_frames": len(af) - split, "k": 256,
           "train_mse": round(train_mse, 6), "holdout_mse": round(hold_mse, 6),
           "threshold": .13, "passed": bool(hold_mse <= .13),
           "scope": "preview audio K=256; frozen k-means; reconstruction only; not learned encoder; no release",
           "elapsed_s": round(time.time() - t0, 1)}
    open(os.path.join(HERE, "atom_l1_native_audio_k256_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
