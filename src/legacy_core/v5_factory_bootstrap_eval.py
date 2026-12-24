# -*- coding: utf-8 -*-
"""Fresh-process factory bootstrap eval:
load factory_toy_v5 as-is (no assistant/teacher/external NSML/RAG),
empty NSML -> first forward writes page0 -> high-conf output -> read page0 -> reload.
"""
import json, os, torch
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
FACT = os.path.join(HERE, "factory_toy_v5")
OUT = os.path.join(HERE, "v5_factory_bootstrap_results.json")
SEEDS = [20262901, 20262902, 20262903]


def read_slot(model, page_idx, slot):
    logits = model.archive_logits(model.nsml_pages[page_idx:page_idx + 1].clone(),
                                  torch.tensor([slot], dtype=torch.long))
    return int(logits.argmax(-1))


def main():
    manifest = json.load(open(os.path.join(FACT, "factory_manifest.json"), encoding="utf-8"))
    files = sorted(os.listdir(FACT))
    forbidden = [f for f in files if any(x in f.lower() for x in ("qwen", "teacher", "assistant", "副脑", "rag"))]
    cards = tr.load_v12_train_cards()
    vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs
    cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for seed in SEEDS:
        path = os.path.join(FACT, "seed_%d.pt" % seed)
        ckpt = torch.load(path, map_location="cpu")
        sd = ckpt["state_dict"]
        model = tr.T3U()
        model.mem_field = torch.zeros(8, dtype=torch.long)
        model.load_state_dict(sd)
        pre_count = int(model.nsml_count.item())
        pre_all_empty = bool((model.nsml_pages == -1).all().item())
        ep = tr.build_unified(cards, seed % 200, "A", seed, modality=0, cls=0)
        model.train()
        out = model.run(ep, control="full")
        post_count = int(model.nsml_count.item())
        page0 = model.nsml_pages[0].tolist()
        page0_valid = (all(0 <= x <= 127 for x in page0[0::2])
                       and all(tr.MEMORY_LO <= x < tr.MEMORY_LO + 16 for x in page0[1::2]))
        mem_target = int(ep["target_ids"][ep["mem_query_pos"]])
        cls_target = int(ep["target_ids"][-1])
        mem_conf = float(torch.softmax(out["mem_logits"], -1).max())
        cls_conf = float(torch.softmax(out["class_logits"], -1).max())
        out_ok = (int(out["mem_logits"].argmax(-1)) == mem_target
                  and int(out["class_logits"].argmax(-1)) == cls_target
                  and mem_conf >= 0.90 and cls_conf >= 0.90)
        with torch.no_grad():
            reads = [read_slot(model, 0, s) for s in range(4)]
            read_ok = reads == page0[1::2]
        # reload factory-after-first-write state
        sd2 = model.state_dict()
        model2 = tr.T3U()
        model2.mem_field = model.mem_field.clone()
        model2.load_state_dict(sd2)
        with torch.no_grad():
            reads2 = [read_slot(model2, 0, s) for s in range(4)]
        state_has = all(k in sd2 for k in ("nsml_pages", "nsml_count",
                                           "arc_q.weight", "arc_slot.weight", "arc_head.weight"))
        checks = {
            "I1_factory_no_assistant": (manifest.get("assistant") == "none"
                                        and manifest.get("teacher") == "none"
                                        and manifest.get("external_nsml") is False
                                        and manifest.get("rag") is False
                                        and not forbidden
                                        and sorted(manifest.get("files", [])) == files),
            "I2_factory_empty_nsml": pre_count == 0 and pre_all_empty,
            "I3_first_forward_builds_page0": (post_count == 1 and page0_valid),
            "I4_high_conf_output": out_ok,
            "I5_page0_neural_read": read_ok and reads2 == reads,
            "I6_state_reload_after_first": (int(model2.nsml_count.item()) == 1
                                            and model2.nsml_pages[0].tolist() == page0
                                            and state_has),
        }
        row = {"seed": seed, "pre_count": pre_count, "post_count": post_count,
               "mem_conf": round(mem_conf, 4), "class_conf": round(cls_conf, 4),
               "page0": page0, "reads": reads, "checks": checks,
               "passed": all(checks.values())}
        rows.append(row)
        print("SEED", seed, "pre", pre_count, "post", post_count,
              "mem_conf", row["mem_conf"], "class_conf", row["class_conf"],
              "page0_read", reads, "passed", row["passed"], flush=True)
    res = {"note": "Factory toy v5 bootstrap smoke: empty local NSML, no assistant/teacher/external NSML/RAG; first forward writes page0; toy only, not 6.8M/full T3/T4/T5/factory release",
           "factory_manifest": manifest, "factory_files": files,
           "rows": rows, "passed": all(r["passed"] for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"],
                                "rows": [{k: r[k] for k in ("seed", "pre_count", "post_count", "passed")} for r in rows]},
                               ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
