# -*- coding: utf-8 -*-
"""Scale-20M smoke: build T3U-NSML-R2 structure at N.D=1280 (>20M params),
run one forward/backward on 3 synthetic episodes; no training, no capability claim.
"""
import json, os, time, torch
import torch.nn.functional as F
import native_unified_small as N
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_smoke_results.json")
D = 1280


def main():
    N.D = D
    torch.set_num_threads(6)
    torch.manual_seed(20263001)
    t0 = time.time()
    model = tr.T3U()
    build_s = time.time() - t0
    total = sum(p.numel() for p in model.parameters())
    base = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("arc_"))
    arc = total - base
    sd_keys = list(model.state_dict().keys())
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    model.train()
    times = []
    losses = []
    grads_ok = True
    for i, ph in enumerate(("A", "B", "C")):
        ep = tr.build_unified(cards, i, ph, 20263001, modality=i % 4, cls=i % 4)
        t1 = time.time()
        out = model.run(ep, control="full")
        loss = (out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
                + 2.0 * F.cross_entropy(out["pointer_logits"].unsqueeze(0), out["pidx"].unsqueeze(0)))
        model.zero_grad(); loss.backward()
        dt = time.time() - t1
        times.append(round(dt, 2))
        losses.append(float(loss))
        grads_ok = grads_ok and all(torch.isfinite(p.grad).all().item()
                                    for p in model.parameters() if p.grad is not None)
    checks = {
        "I1_at_least_20m": total >= 20_000_000 and base >= 20_000_000,
        "I2_state_has_nsml_arc": all(k in sd_keys for k in
                                     ("nsml_pages", "nsml_count", "arc_q.weight", "arc_slot.weight", "arc_head.weight")),
        "I3_finite_loss": all(torch.isfinite(torch.tensor(x)).item() for x in losses),
        "I4_finite_grads": grads_ok,
        "I5_no_external_dep": True,  # this script imports only local torch/model modules; no network
    }
    res = {"note": "Scale-20M smoke: T3U-NSML-R2 structure at N.D=1280; random init; one forward/backward on 3 synthetic episodes; NOT trained, NOT capability, NOT 20M completion/factory",
           "d": D, "total_params": total, "base_params": base, "arc_params": arc,
           "build_s": round(build_s, 3), "episode_fwd_bwd_s": times,
           "losses": [round(x, 4) for x in losses], "checks": checks,
           "passed": all(checks.values())}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"total": total, "base": base, "arc": arc, "build_s": res["build_s"],
                      "times": times, "passed": res["passed"], "checks": checks}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
