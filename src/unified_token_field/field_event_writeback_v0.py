# -*- coding: utf-8 -*-
"""Event readout -> high-confidence writeback to the same unified field.
Train full attention readout (no feedback token in input); on test fields with
confidence >= 0.9, append predicted feedback_control token back to the field.
No labels beyond world feedback; no slow loop; candidate symbols not atoms."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field import UnifiedTokenField, OFFSET, MODALITY_IDS, VOCAB_SIZE
from native_vq_tokenizer import KMeansCodebook, image_patches
from field_contrastive_v1 import collect_obs
from field_trajectory_event_v1 import scene, TARGETS, EVENT_CODES
from field_event_readout_v0 import EventFieldModel, make_pre_field, CLASSES

D = 64


def main():
    torch.manual_seed(5)
    rules = json.load(open(os.path.join(HERE, "real_rule_coverage_auto_v0_results.json"),
                           encoding="utf-8"))["rules"]
    all_obs = collect_obs(240, seed=20261010)
    X = np.vstack([image_patches(im, patch=4) for im in all_obs])
    cb = KMeansCodebook(k=16, seed=20261010).fit(X, iters=30)
    rng = np.random.default_rng(20261300)
    scenes = []
    for target in TARGETS:
        for _ in range(30):
            scenes.append(scene(target, rng))
    labels = [CLASSES.index(ev) for _, _, ev in scenes]
    fields = [make_pre_field(o, a, rules, cb, include_image=True, include_rules=True)
              for o, a, _ in scenes]
    ids = torch.cat([f.to_tensors()[0] for f in fields], 0)
    mids = torch.cat([f.to_tensors()[1] for f in fields], 0)
    lab = torch.tensor(labels, dtype=torch.long)
    perm = torch.randperm(240)
    tr, te = perm[:200], perm[200:]
    model = EventFieldModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        model.train()
        for i in range(0, 200, 16):
            idx = tr[i:i + 16]
            loss = F.cross_entropy(model(ids[idx], mids[idx]), lab[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(ids[te], mids[te])
        probs = torch.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        acc = float((pred == lab[te]).float().mean())
    writeback = 0; writeback_total = 0.0; summaries = []
    for t_i in te.tolist():
        if float(conf[te.tolist().index(t_i)]) < 0.9:
            continue
        p = int(pred[te.tolist().index(t_i)])
        code = EVENT_CODES[CLASSES[p]]
        fields[t_i].append("text", "feedback_control", code)
        fields[t_i].assert_unified()
        writeback += 1; writeback_total += float(conf[te.tolist().index(t_i)])
        summaries.append(fields[t_i].summary())
    fp = os.path.join(HERE, "field_event_writeback_v0_field.json")
    fields[te[0].item()].save(fp)
    fld2 = UnifiedTokenField.load(fp); fld2.assert_unified()
    sd = os.path.join(HERE, "field_event_writeback_v0_model.pt")
    torch.save(model.state_dict(), sd)
    model2 = EventFieldModel()
    model2.load_state_dict(torch.load(sd, map_location="cpu", weights_only=True))
    model2.eval()
    with torch.no_grad():
        out_ok = bool(torch.equal(model(ids[te], mids[te]), model2(ids[te], mids[te])))
    res = {
        "note": "event readout -> high-confidence feedback token writeback into same field; "
                "no feedback token in input; no slow loop; candidate symbols not atoms; not L1/paper",
        "test_event_accuracy": acc,
        "test_high_conf_threshold": 0.9,
        "test_high_conf_writebacks": writeback,
        "test_n": int(len(te)),
        "writeback_mean_confidence": (writeback_total / writeback) if writeback else None,
        "writeback_tokens_total": sum(s["total_tokens"] for s in summaries),
        "writeback_example_modalities": summaries[0]["by_modality"] if summaries else None,
        "field_roundtrip": fld2.to_state() == fields[te[0].item()].to_state(),
        "state_dict_roundtrip_exact": out_ok,
    }
    open(os.path.join(HERE, "field_event_writeback_v0_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
