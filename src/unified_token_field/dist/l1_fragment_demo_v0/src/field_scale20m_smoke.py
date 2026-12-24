# -*- coding: utf-8 -*-
"""20M+ capacity smoke for the unified flat-field FieldModel (no training).
Check params >=20M, forward/backward finite, state_dict shape; not capability."""
import json, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import VOCAB_SIZE, MODALITIES
from field_model import FieldModel

D = 1600


def main():
    torch.set_num_threads(4); torch.manual_seed(0)
    fld_json = json.load(open(os.path.join(HERE, "field_v12_field.json"), encoding="utf-8"))
    toks = [t["token_id"] for t in fld_json["tokens"]]
    mods = [t["modality_id"] for t in fld_json["tokens"]]
    x = torch.tensor(toks, dtype=torch.long).unsqueeze(0)
    m = torch.tensor(mods, dtype=torch.long).unsqueeze(0)
    model = FieldModel(vocab_size=VOCAB_SIZE, num_modalities=len(MODALITIES), d=D)
    params = model.param_count()
    t0 = time.time()
    logits = model(x, m)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
    t1 = time.time()
    loss.backward()
    t2 = time.time()
    grads_ok = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    sd = model.state_dict()
    res = {"prereg": "field_scale20m_smoke_preregistration.md",
           "module": "FieldModel(vocab=%d, modalities=%d, d=%d)" % (VOCAB_SIZE, len(MODALITIES), D),
           "params": params, "params_ge_20m": bool(params >= 20_000_000),
           "input_tokens": len(toks), "loss": round(float(loss.item()), 5),
           "forward_ok": bool(torch.isfinite(logits).all()), "grads_finite": grads_ok,
           "forward_s": round(t1 - t0, 2), "backward_s": round(t2 - t1, 2),
           "state_dict_tensors": len(sd), "state_dict_bytes_MB": round(sum(v.numel() * v.element_size() for v in sd.values()) / 1048576, 1),
           "note": "20M+ capacity/forward-backward smoke on CPU; NOT trained; no capability; not 500M; not full T2/T3/T4/T5; no release."}
    open(os.path.join(HERE, "field_scale20m_smoke_results.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
