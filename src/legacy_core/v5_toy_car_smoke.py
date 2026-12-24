# -*- coding: utf-8 -*-
"""V5 toy car smoke (single model, 3 local ckpts, no training):
load T3U-NSML-R2 -> one episode -> high-confidence class/mem -> write page 1501 ->
old page0 still readable -> state_dict reload -> T3U small eval. Toy only.
"""
import json, os, torch
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "v5_toy_car_smoke_results.json")
SEEDS = [20262901, 20262902, 20262903]
CKPT_DIR = os.path.join(HERE, "nsml_reload_ckpts")


def main():
    cards = tr.load_v12_train_cards()
    vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs
    cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for seed in SEEDS:
        ckpt_path = os.path.join(CKPT_DIR, "seed_%d.pt" % seed)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt["state_dict"]
        model = tr.T3U()
        model.mem_field = torch.zeros_like(state["mem_field"])
        model.load_state_dict(state)
        pre_count = int(model.nsml_count.item())
        page0 = model.nsml_pages[0].tolist()
        last = model.nsml_pages[pre_count - 1].tolist()
        arch_pre = tr.eval_archive(model)
        ep = tr.build_unified(cards, seed % 200, "A", seed, modality=0, cls=0)
        model.train()
        out = model.run(ep, control="full")
        post_count = int(model.nsml_count.item())
        new_page = model.nsml_pages[pre_count].tolist() if post_count > pre_count else []
        mem_field = model.mem_field.tolist()
        mem_target = int(ep["target_ids"][ep["mem_query_pos"]])
        class_target = int(ep["target_ids"][-1])
        mem_pred = int(out["mem_logits"].argmax(-1))
        class_pred = int(out["class_logits"].argmax(-1))
        mem_conf = float(torch.softmax(out["mem_logits"], -1).max())
        class_conf = float(torch.softmax(out["class_logits"], -1).max())
        output_ok = (mem_pred == mem_target and class_pred == class_target
                     and mem_conf >= 0.90 and class_conf >= 0.90)
        page_ok = (new_page == mem_field
                   and all(0 <= x <= 127 for x in new_page[0::2])
                   and all(tr.MEMORY_LO <= x < tr.MEMORY_LO + 16 for x in new_page[1::2]))
        page0_unchanged = model.nsml_pages[0].tolist() == page0
        # state_dict reload after the new write
        sd = model.state_dict()
        model2 = tr.T3U()
        model2.mem_field = model.mem_field.clone()
        model2.load_state_dict(sd)
        post2_count = int(model2.nsml_count.item())
        post2_page0 = model2.nsml_pages[0].tolist()
        post2_new = model2.nsml_pages[pre_count].tolist()
        arch_post = tr.eval_archive(model2)
        full = tr.eval_all(model2, cards, seed, "A", "full", 4)
        nomem = tr.eval_all(model2, cards, seed, "A", "no_memory", 4)
        corrupt = tr.eval_all(model2, cards, seed, "A", "corrupt", 4)
        wrong = tr.eval_all(model2, cards, seed, "A", "wrong_cue", 4)
        checks = {
            "I1_local_ckpt_pre": (os.path.exists(ckpt_path) and pre_count == 1500
                                  and arch_pre["mean"] == 1.0 and arch_pre["page0_mean"] == 1.0),
            "I2_high_conf_output": output_ok,
            "I3_writeback_page1501": (post_count == 1501 and page_ok and page0_unchanged),
            "I4_reload_after_write": (post2_count == post_count and post2_page0 == page0
                                      and post2_new == new_page
                                      and "nsml_pages" in sd and "nsml_count" in sd
                                      and "arc_q.weight" in sd and "arc_slot.weight" in sd and "arc_head.weight" in sd
                                      and arch_post["mean"] == 1.0 and arch_post["page0_mean"] == 1.0),
            "I5_task_not_collapsed": (all(v >= 0.70 for v in full[0].values())
                                      and full[1] >= 0.90 and full[2] >= 0.70
                                      and nomem[2] <= 0.40 and corrupt[2] <= 0.40
                                      and all(v <= 0.25 for v in wrong[0].values())),
        }
        passed = all(checks.values())
        row = {"seed": seed, "pre_count": pre_count, "post_count": post_count,
               "mem_target": mem_target, "class_target": class_target,
               "mem_pred": mem_pred, "class_pred": class_pred,
               "mem_conf": round(mem_conf, 4), "class_conf": round(class_conf, 4),
               "page1501": new_page, "page0_unchanged": page0_unchanged,
               "archive_pre": arch_pre, "archive_post": arch_post,
               "full": full, "nomem": nomem, "corrupt": corrupt, "wrong": wrong,
               "checks": checks, "passed": passed}
        rows.append(row)
        print("SEED", seed, "pre", pre_count, "post", post_count,
              "mem_conf", row["mem_conf"], "class_conf", row["class_conf"],
              "passed", passed, "checks", checks, flush=True)
    res = {"note": "V5 toy car smoke: local T3U-NSML-R2 ckpt -> high-confidence output -> page1501 writeback -> old page read -> state reload; toy only, not 6.8M/full T3/T4/T5/factory",
           "rows": rows, "passed": all(r["passed"] for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"],
                                "rows": [{k: r[k] for k in ("seed", "mem_conf", "class_conf", "passed")} for r in rows]},
                               ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
