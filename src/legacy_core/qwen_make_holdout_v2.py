# -*- coding: utf-8 -*-
"""qwen_make_holdout_v2.py: local qwen3-vl:4b generation of 30 new Gate2c questions.
This window takes over only because no new_holdout_v2 file appeared after waiting.
"""
import json, os, re, urllib.request, time, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)


def load_json(p):
    return json.load(open(p, encoding="utf-8"))


def extract_qs(obj, out, depth=0):
    if depth > 8:
        return
    if isinstance(obj, dict):
        for k in ("q", "prompt", "question", "query"):
            if isinstance(obj.get(k), str) and obj[k].strip():
                out.append(obj[k].strip())
        for k, v in obj.items():
            if k in ("q", "prompt", "question", "query"):
                continue
            if isinstance(v, (dict, list)):
                extract_qs(v, out, depth + 1)
    elif isinstance(obj, list):
        for x in obj:
            if isinstance(x, str) and x.strip():
                out.append(x.strip())
            else:
                extract_qs(x, out, depth + 1)


def main():
    man = load_json(os.path.join(HERE, "gate2c_manifest.json"))
    kb = man["kb"]
    by = {x["id"]: x for x in kb}
    # 30 slots: 12 uncovered by v1 + 18 others, deterministic
    v1 = load_json(os.path.join(HERE, "new_holdout_v1.json"))
    covered = {x["source_kb_id"] for x in v1["items"]}
    uncovered = [x["id"] for x in kb if x["id"] not in covered]
    rest = [x["id"] for x in kb if x["id"] in covered]
    slots = uncovered + rest[:30 - len(uncovered)]
    slots = slots[:30]
    qs = []
    extract_qs(man.get("train_queries", []), qs)
    for key in ("P17", "R15", "clean32", "fam_clean"):
        extract_qs(man.get(key, []), qs)
    for name in ("loop_fresh24.json", "loop_fresh25.json", "new_holdout_v1.json"):
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            extract_qs(load_json(p), qs)
    for rel in ("教材/qa_短答训练.json", "教材/qa_probe.json", "教材/qa_留出.json", "教材/qa_留出_v2.json"):
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            extract_qs(load_json(p), qs)
    # dedupe existing questions, keep at most 220 (prompt budget)
    seen = set(); old = []
    for q in qs:
        k = re.sub(r"\s+", "", q)
        if k not in seen:
            seen.add(k); old.append(q)
    old = old[:140]
    facts = [{"id": s, "q": by[s]["q"], "a": by[s]["a"]} for s in slots]
    prompt = (
        "你是出题人。只根据下面给出的 KB 事实，为每个 slot 写 1 道新的中文问法（自然口语，不要照抄 KB 原问法）。\n"
        "输出严格 JSON 数组，不要解释、不要 markdown；每个元素:\n"
        '{"id":"q2-01","q":"新的中文问法","a":"逐字等于该 slot 的 a","must_contain":["1到3个连续词"],"source_kb_id":"slot_id"}\n'
        "硬要求：\n"
        "1) a 必须逐字复制对应 slot 的 a，不能改字/加字；\n"
        "2) must_contain 非空、每项必须原样出现在 a 中、且不能出现在 q 中；\n"
        "3) source_kb_id 必须是给定 slot；\n"
        "4) 不要与【已用问法】重复或近似；\n"
        "5) 每个 slot 只出一题，共 30 题；id 用 q2-01..q2-30。\n\n"
        "【KB 事实】\n" + json.dumps(facts, ensure_ascii=False) + "\n\n"
        "【已用问法（不要重复）】\n" + json.dumps(old, ensure_ascii=False)
    )
    raw_prompt = os.path.join(HERE, "qwen_new_holdout_prompt.txt")
    open(raw_prompt, "w", encoding="utf-8").write(prompt)
    body = {"model": "qwen3-vl:4b", "prompt": prompt, "stream": False,
            "options": {"num_ctx": 8192, "num_predict": 4096, "temperature": 0.7}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode())
    print("elapsed", round(time.time() - t, 1), "done", d.get("done"), "reason", d.get("done_reason"),
          "eval", d.get("eval_count"), "resp_len", len(d.get("response", "")),
          "thinking_len", len(d.get("thinking", "")), flush=True)
    txt = d.get("response", "")
    open(os.path.join(HERE, "qwen_new_holdout_raw.json"), "w", encoding="utf-8").write(
        json.dumps({"response": txt, "thinking": d.get("thinking", ""), "done_reason": d.get("done_reason"),
                    "eval_count": d.get("eval_count")}, ensure_ascii=False, indent=1))
    print("RAW_TAIL", repr(txt[-500:]), flush=True)
    # parse JSON array
    items = None
    try:
        items = json.loads(txt)
    except Exception:
        m = re.search(r"\[.*\]", txt, re.S)
        if m:
            try:
                items = json.loads(m.group(0))
            except Exception as e:
                print("PARSE_FAIL", repr(e), flush=True)
    if not isinstance(items, list):
        print("NO_JSON_ARRAY", flush=True); return
    # normalize / keep only valid KB sources
    out = []
    for i, x in enumerate(items):
        if not isinstance(x, dict):
            continue
        sid = x.get("source_kb_id")
        if sid not in by:
            continue
        out.append({
            "id": f"q2-{len(out)+1:02d}",
            "q": str(x.get("q", "")).strip(),
            "a": str(x.get("a", "")).strip(),
            "must_contain": x.get("must_contain", []),
            "source_kb_id": sid,
        })
    payload = {"version": "new_holdout_v2", "created": "2026-12-22",
               "mark": "本地 Qwen3-VL:4b 生成；用户授权（按原话 15:06 重申）；非人审",
               "note": "由 Qwen3-VL:4b 根据 42 条 KB 事实生成；只用于 Gate2c 新卷候选；未人审；待审计后冻结。",
               "kb_source": "教材/qa_短答训练.json", "kb_slots_total": 42,
               "n_items": len(out), "items": out}
    open(os.path.join(HERE, "new_holdout_v2_qwen.json"), "w", encoding="utf-8").write(
        json.dumps(payload, ensure_ascii=False, indent=1))
    print("PARSED", len(out), "slots", [x["source_kb_id"] for x in out], flush=True)


if __name__ == "__main__":
    main()
