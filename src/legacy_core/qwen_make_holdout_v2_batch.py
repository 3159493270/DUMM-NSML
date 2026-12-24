# -*- coding: utf-8 -*-
"""qwen_make_holdout_v2_batch.py: qwen3-vl:4b in 3 batches of 10 to avoid thinking budget exhaustion."""
import json, os, re, urllib.request, time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)


def load(p): return json.load(open(p, encoding="utf-8"))


def extract_qs(obj, out, depth=0):
    if depth > 8: return
    if isinstance(obj, dict):
        for k in ("q", "prompt", "question", "query"):
            if isinstance(obj.get(k), str) and obj[k].strip(): out.append(obj[k].strip())
        for k, v in obj.items():
            if k in ("q", "prompt", "question", "query"): continue
            if isinstance(v, (dict, list)): extract_qs(v, out, depth + 1)
    elif isinstance(obj, list):
        for x in obj:
            if isinstance(x, str) and x.strip(): out.append(x.strip())
            else: extract_qs(x, out, depth + 1)


def ask(facts, old, tag):
    prompt = (
        "你是出题人。只根据给出的 KB 事实，为每个 slot 写 1 道新的中文问法。\n"
        "输出严格 JSON 数组，不要解释、不要 markdown；每项:\n"
        '{"id":"q2-01","q":"新的中文问法","a":"逐字等于该 slot 的 a","must_contain":["1到3个连续词"],"source_kb_id":"slot_id"}\n'
        "硬要求：a 逐字复制；must_contain 非空、每项原样在 a 中且不在 q 中；source_kb_id 正确；不重复旧问法；每 slot 1 题。\n"
        "【KB 事实】\n" + json.dumps(facts, ensure_ascii=False) + "\n"
        "【已用问法（不要重复）】\n" + json.dumps(old, ensure_ascii=False)
    )
    body = {"model": "qwen3-vl:4b", "prompt": prompt, "stream": False, "format": "json",
            "options": {"num_ctx": 12288, "num_predict": 8192, "temperature": 0.7}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode())
    txt = d.get("response", "")
    print(tag, "elapsed", round(time.time() - t, 1), "done", d.get("done"), "reason", d.get("done_reason"),
          "eval", d.get("eval_count"), "resp", len(txt), "think", len(d.get("thinking", "")), flush=True)
    open(os.path.join(HERE, f"qwen_new_holdout_{tag}_raw.json"), "w", encoding="utf-8").write(
        json.dumps({"response": txt, "thinking": d.get("thinking", ""), "done_reason": d.get("done_reason"), "eval_count": d.get("eval_count")}, ensure_ascii=False, indent=1))
    items = None
    try: items = json.loads(txt)
    except Exception:
        m = re.search(r"\[.*\]", txt, re.S)
        if m:
            try: items = json.loads(m.group(0))
            except Exception as e: print("PARSE_FAIL", tag, repr(e), flush=True)
    return items if isinstance(items, list) else []


def main():
    man = load(os.path.join(HERE, "gate2c_manifest.json")); kb = man["kb"]; by = {x["id"]: x for x in kb}
    v1 = load(os.path.join(HERE, "new_holdout_v1.json")); covered = {x["source_kb_id"] for x in v1["items"]}
    uncovered = [x["id"] for x in kb if x["id"] not in covered]; rest = [x["id"] for x in kb if x["id"] in covered]
    slots = (uncovered + rest)[:30]
    qs = []
    extract_qs(man.get("train_queries", []), qs)
    for key in ("P17", "R15", "clean32", "fam_clean"): extract_qs(man.get(key, []), qs)
    for name in ("loop_fresh24.json", "loop_fresh25.json", "new_holdout_v1.json"):
        p = os.path.join(HERE, name)
        if os.path.exists(p): extract_qs(load(p), qs)
    for rel in ("教材/qa_短答训练.json", "教材/qa_probe.json", "教材/qa_留出.json", "教材/qa_留出_v2.json"):
        p = os.path.join(BASE, rel)
        if os.path.exists(p): extract_qs(load(p), qs)
    seen = set(); old = []
    for q in qs:
        k = re.sub(r"\s+", "", q)
        if k not in seen: seen.add(k); old.append(q)
    old = old[:140]
    out = []
    for bi in range(0, 30, 10):
        group = slots[bi:bi + 10]
        facts = [{"id": s, "q": by[s]["q"], "a": by[s]["a"]} for s in group]
        got = ask(facts, old, f"b{bi // 10 + 1}")
        print("batch", bi // 10 + 1, "items", len(got), flush=True)
        for x in got:
            if not isinstance(x, dict): continue
            sid = x.get("source_kb_id")
            if sid not in by or sid not in group: continue
            if any(y["source_kb_id"] == sid for y in out): continue
            out.append({"id": f"q2-{len(out)+1:02d}", "q": str(x.get("q", "")).strip(), "a": str(x.get("a", "")).strip(),
                        "must_contain": x.get("must_contain", []), "source_kb_id": sid})
        print("total", len(out), flush=True)
    payload = {"version": "new_holdout_v2", "created": "2026-12-22",
               "mark": "本地 Qwen3-VL:4b 生成（用户授权 15:06 重申）；非人审",
               "note": "由 Qwen3-VL:4b 分 3 批根据 KB 事实生成；只用于 Gate2c 新卷候选；未人审；待审计后冻结。",
               "kb_source": "教材/qa_短答训练.json", "kb_slots_total": 42, "n_items": len(out), "items": out}
    open(os.path.join(HERE, "new_holdout_v2_qwen.json"), "w", encoding="utf-8").write(json.dumps(payload, ensure_ascii=False, indent=1))
    print("WROTE", len(out), [x["source_kb_id"] for x in out], flush=True)


if __name__ == "__main__":
    main()
