# -*- coding: utf-8 -*-
"""Fresh-process reload check for T3U-NSML-R2 checkpoints.
Loads only local torch ckpt files written by t3u_nsml_reload.py, rebuilds T3U,
and recomputes T3U metrics + archive read. No training, no external NSML/RAG.
"""
import json, os, torch
import t3u_nsml_read_node as tr

HERE = os.path.dirname(os.path.abspath(__file__))
META = os.path.join(HERE, "t3u_nsml_reload_meta.json")
OUT = os.path.join(HERE, "t3u_nsml_reload_results.json")
CKPT_DIR = os.path.join(HERE, "nsml_reload_ckpts")


def norm(x):
    return json.loads(json.dumps(x, ensure_ascii=False))


def main():
    meta = json.load(open(META, encoding="utf-8"))
    cards = tr.load_v12_train_cards()
    vs, _ = tr.load_video_cards()
    cards["video_cards"] = vs
    cards["audio_cards"] = tr.load_audio_cards()
    rows = []
    for row in meta["runs"]:
        seed = int(row["seed"])
        ckpt_path = os.path.join(CKPT_DIR, row["checkpoint"])
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model = tr.T3U()
        model.mem_field = torch.zeros_like(ckpt["state_dict"]["mem_field"])
        model.load_state_dict(ckpt["state_dict"])
        full = {ph: tr.eval_all(model, cards, seed, ph, "full", 8) for ph in ("A", "B", "C")}
        nomem = {ph: tr.eval_all(model, cards, seed, ph, "no_memory", 8) for ph in ("A", "B", "C")}
        corrupt = {ph: tr.eval_all(model, cards, seed, ph, "corrupt", 8) for ph in ("A", "B", "C")}
        wrong = {ph: tr.eval_all(model, cards, seed, ph, "wrong_cue", 8) for ph in ("A", "B", "C")}
        arch = tr.eval_archive(model)
        n = int(model.nsml_count.item())
        p0 = model.nsml_pages[0].tolist()
        last = model.nsml_pages[n - 1].tolist() if n > 0 else []
        reloaded = {
            "class_full": {ph: full[ph][0] for ph in full},
            "class_wrong_cue": {ph: wrong[ph][0] for ph in wrong},
            "pointer_acc": {ph: full[ph][1] for ph in full},
            "pointer_acc_wrong_cue": {ph: wrong[ph][1] for ph in wrong},
            "mem_full": {ph: full[ph][2] for ph in full},
            "mem_no_memory": {ph: nomem[ph][2] for ph in nomem},
            "mem_corrupt": {ph: corrupt[ph][2] for ph in corrupt},
            "write_acc": {ph: [full[ph][3], full[ph][4]] for ph in full},
            "nsml_count": n, "nsml_page0": p0, "nsml_last_page": last,
            "archive": arch,
        }
        keys = ("class_full", "class_wrong_cue", "pointer_acc", "pointer_acc_wrong_cue",
                "mem_full", "mem_no_memory", "mem_corrupt", "write_acc",
                "nsml_count", "nsml_page0", "nsml_last_page", "archive")
        matched = all(norm(reloaded[k]) == norm(row[k]) for k in keys)
        state = ckpt["state_dict"]
        state_has = all(k in state for k in ("nsml_pages", "nsml_count",
                                             "arc_q.weight", "arc_slot.weight", "arc_head.weight"))
        ok = (os.path.exists(ckpt_path) and n == 1500 and matched and state_has
              and arch["mean"] >= 0.90 and arch["page0_mean"] == 1.0)
        rows.append({"seed": seed, "checkpoint": row["checkpoint"],
                     "checkpoint_bytes": os.path.getsize(ckpt_path),
                     "matched_original": matched, "state_has": state_has,
                     "nsml_count": n, "archive": arch, "ok": ok})
        print("SEED", seed, "forced_equal", matched, "state_has", state_has,
              "archive", arch["mean"], "page0", arch["page0_mean"], "ok", ok, flush=True)
    res = {"note": "Fresh-process local ckpt reload of T3U-NSML-R2; only local torch files; no external NSML/RAG; toy",
           "rows": rows, "passed": all(r["ok"] for r in rows)}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps({"passed": res["passed"],
                                "rows": [{k: r[k] for k in ("seed", "matched_original", "ok")} for r in rows]},
                               ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
