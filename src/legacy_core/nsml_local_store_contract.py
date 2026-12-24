# -*- coding: utf-8 -*-
"""NSML-A3 self-contained local persistence contract (NOT neural model).
Writes archive + paged stream state to ONE local JSON file, clears in-memory
objects, reloads from that file, and checks no external NSML/RAG path is needed.
"""
import ast, json, os
from nsml_archive_contract import NSMLArchive
from nsml_paged_stream import NSMLPagedStream

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "nsml_local_store_results.json")
STORE = os.path.join(HERE, "nsml_local_store_file.json")


def main():
    a = NSMLArchive(capacity=4)
    for k in range(4):
        a.write(k, "v%d" % k, "initial")
    a.write(2, "v2_new", "correction")
    a.write(4, "v4", "evict")
    a.decay(0.5); a.decay(0.5)
    s = NSMLPagedStream(page_size=4, active_pages=2)
    for t in range(30):
        s.write(t)
    payload = {"archive": a.state_dict(), "stream": s.state_dict()}
    with open(STORE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False)
    # drop in-memory objects, reload only from the local file
    del a, s, payload
    loaded = json.load(open(STORE, encoding="utf-8"))
    a2 = NSMLArchive()
    a2.load_state_dict(loaded["archive"])
    s2 = NSMLPagedStream()
    s2.load_state_dict(loaded["stream"])

    text = open(STORE, encoding="utf-8").read()
    hist2 = a2.history(2)
    arch_recall = {str(k): a2.recall(k) for k in range(5)}
    pages_before = sorted(s2.pages)
    active_before = list(s2.active)
    dust_before = [i for i, p in s2.pages.items() if p["status"] == "dust"]
    all_tok = s2.all_tokens()
    p1 = s2.page_tokens(1)
    s2.revive_page(1)
    revive_ok = (1 in s2.active and s2.page_tokens(1) == p1)

    # AST-based import check (do not grep the source for the forbidden words themselves)
    tree = ast.parse(open(__file__, encoding="utf-8").read())
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append(node.module or "")
    no_net_imports = not any(m.split(".")[0] in ("requests", "urllib", "http", "httpx", "socket")
                             for m in mods)
    checks = {
        "I1_single_local_file": (os.path.exists(STORE) and os.path.getsize(STORE) > 0
                                 and isinstance(loaded, dict)
                                 and set(loaded.keys()) == {"archive", "stream"}
                                 and "http" not in text and "://" not in text
                                 and "requests" not in text and "rag" not in text.lower()),
        "I2_archive_reload_version_dust": (len(hist2) == 2 and hist2[0]["value"] == "v2"
                                           and hist2[0]["status"] == "superseded"
                                           and hist2[1]["value"] == "v2_new"
                                           and len(a2.nodes) == 6
                                           and arch_recall == {"0": "v0", "1": "v1", "2": "v2_new",
                                                               "3": "v3", "4": "v4"}),
        "I3_stream_reload_lossless": (pages_before == [1, 2, 3, 4, 5, 6, 7, 8]
                                      and active_before == [7, 8]
                                      and dust_before == [1, 2, 3, 4, 5, 6]
                                      and all_tok == list(range(30))
                                      and p1 == [0, 1, 2, 3] and revive_ok),
        "I4_no_external_dependency": no_net_imports and os.path.exists(STORE),
        "I5_self_contained_restore": (len(hist2) == 2 and all_tok == list(range(30))
                                      and arch_recall["2"] == "v2_new"),
    }
    res = {"note": "NSML-A3 self-contained local archive persistence contract; library-level, NOT neural model; one local JSON file; no external NSML/RAG dependency",
           "store_file": os.path.basename(STORE), "store_bytes": os.path.getsize(STORE),
           "checks": checks, "passed": all(checks.values()),
           "archive_nodes": len(a2.nodes), "archive_recall": arch_recall,
           "pages": pages_before, "active_before": active_before, "dust_before": dust_before,
           "all_tokens_equal_30": all_tok == list(range(30)), "revive_page1": revive_ok}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"passed": res["passed"], "checks": res["checks"],
                      "store_bytes": res["store_bytes"], "archive_nodes": res["archive_nodes"],
                      "pages": res["pages"], "active_before": res["active_before"],
                      "dust_before": res["dust_before"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
