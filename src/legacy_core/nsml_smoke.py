# -*- coding: utf-8 -*-
"""NSML 最小后端 smoke：写入→重新加载→trust 过滤；不碰 G:\\_memory。"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nsml_min import NSMLStore, DEFAULT_PATH

OUT = os.path.join(HERE, "nsml_smoke_results.json")


def main():
    path = os.path.join(HERE, "nsml_smoke_store.jsonl")
    if os.path.exists(path): os.remove(path)
    s = NSMLStore(path)
    s.write("mem_a", [1, 2, 3, 4], trust=0.9, source="book_analects")
    s.write("mem_b", [5, 6, 7], trust=0.4, source="Tutorial.md")
    s.write("mem_c", [8, 9], trust=0.8, source="API.md")
    # 重新实例化，验证磁盘持久化
    s2 = NSMLStore(path)
    blocks = s2.load(); kept = s2.trust_filter(threshold=0.5)
    r = s2.replay_round(0.5)
    res = {"note": "NSML minimal persistent backend smoke; not production NSML/AGI",
           "path": path, "written": 3, "loaded": len(blocks),
           "ids": [b["id"] for b in blocks],
           "kept_ids": [b["id"] for b in kept],
           "replay_kept": r["kept"], "replay_total": r["total"],
           "hash_mem_a": s2.token_hash([1, 2, 3, 4]),
           "persisted": bool(len(blocks) == 3 and [b["id"] for b in kept] == ["mem_a", "mem_c"]),
           "passed": bool(len(blocks) == 3 and [b["id"] for b in kept] == ["mem_a", "mem_c"])}
    open(OUT, "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
