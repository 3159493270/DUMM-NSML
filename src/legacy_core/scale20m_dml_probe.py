# -*- coding: utf-8 -*-
"""Scale-20M DirectML probe: nn.GRU DML fallback error + custom matmul GRU
(DGRU) feasibility/equivalence/fwd-bwd timing for T3U at d=128/1280. No training."""
import json, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml as dml
import native_unified_small as N
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "scale20m_dml_results.json")


class DGRU(nn.Module):
    """GRU math in matmul ops (DML-friendly); returns (seq, None) like nn.GRU."""
    def __init__(self, g):
        super().__init__()
        self.D = g.hidden_size
        self.weight_ih = nn.Parameter(g.weight_ih_l0.detach().clone())
        self.weight_hh = nn.Parameter(g.weight_hh_l0.detach().clone())
        self.bias_ih = nn.Parameter(g.bias_ih_l0.detach().clone())
        self.bias_hh = nn.Parameter(g.bias_hh_l0.detach().clone())

    def forward(self, x):
        B, L, D = x.shape
        h = torch.zeros(B, self.D, device=x.device, dtype=x.dtype)
        out = []
        for t in range(L):
            gi = F.linear(x[:, t, :], self.weight_ih, self.bias_ih)
            gh = F.linear(h, self.weight_hh, self.bias_hh)
            r = torch.sigmoid(gi[:, :D] + gh[:, :D])
            z = torch.sigmoid(gi[:, D:2 * D] + gh[:, D:2 * D])
            n = torch.tanh(gi[:, 2 * D:] + r * gh[:, 2 * D:])
            h = (1 - z) * n + z * h
            out.append(h)
        return torch.stack(out, 1), None


def main():
    torch.set_num_threads(6)
    dev = dml.device()
    device_name = dml.device_name(0) if hasattr(dml, "device_name") else "unknown"
    # CPU equivalence of DGRU vs nn.GRU
    g = nn.GRU(16, 16, batch_first=True)
    x = torch.randn(1, 7, 16)
    y0, _ = g(x)
    y1, _ = DGRU(g)(x)
    eq_diff = float((y0 - y1).abs().max())
    # original nn.GRU on DML: capture fallback failure
    gru_err = None
    try:
        gd = nn.GRU(16, 16, batch_first=True).to(dev)
        xd = torch.randn(1, 7, 16).to(dev)
        _ = gd(xd)
    except Exception as e:
        gru_err = type(e).__name__ + ": " + str(e)[:200]
    results = {"d": [], "gru_cpu_max_diff": eq_diff, "torch_directml_device": device_name,
               "nn_gru_dml_error": gru_err}
    cards = tr.load_v12_train_cards(); vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs; cards["audio_cards"] = tr.load_audio_cards()
    for d in (128, 1280):
        N.D = d
        torch.manual_seed(20263001)
        model = tr.T3U()
        params = sum(p.numel() for p in model.parameters())
        model.gru = DGRU(model.gru)
        model = model.to(dev)
        ep = tr.build_unified(cards, 0, "A", 20263001)
        ep = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ep.items()}
        model.train()
        t1 = time.time(); out = model.run(ep, control="full"); fwd = time.time() - t1
        loss = out["class_loss"] + out["mem_loss"] + out["key_loss"] + out["value_loss"]
        t2 = time.time(); loss.backward(); bwd = time.time() - t2
        grads_ok = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        results["d"].append({"d": d, "params": params, "forward_s": round(fwd, 2),
                             "backward_s": round(bwd, 2),
                             "loss_finite": bool(torch.isfinite(loss).item()),
                             "grads_finite": bool(grads_ok)})
        print("d", d, "params", params, "fwd", round(fwd, 2), "bwd", round(bwd, 2),
              "finite", bool(torch.isfinite(loss).item()), grads_ok, flush=True)
    big = next(x for x in results["d"] if x["d"] == 1280)
    checks = {
        "I1_dgru_cpu_equal": eq_diff < 1e-5,
        "I2_dml_d128_works": next(x for x in results["d"] if x["d"] == 128)["loss_finite"]
                              and next(x for x in results["d"] if x["d"] == 128)["grads_finite"],
        "I3_dml_d1280_over_20m": big["params"] >= 20_000_000 and big["loss_finite"] and big["grads_finite"],
        "I4_nn_gru_dml_failure_recorded": gru_err is not None,
    }
    results["checks"] = checks
    results["passed"] = all(checks.values())
    results["note"] = "Scale-20M DirectML probe: custom DGRU; no training; not capability; GRU nn.GRU on DML fails"
    open(OUT, "w", encoding="utf-8").write(json.dumps(results, ensure_ascii=False, indent=1))
    print(json.dumps({"passed": results["passed"], "checks": checks,
                      "gru_err": gru_err, "results": results["d"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
