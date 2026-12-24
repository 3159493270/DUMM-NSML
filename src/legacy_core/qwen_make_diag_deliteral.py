# -*- coding: utf-8 -*-
"""qwen_make_holdout_v2_small.py: qwen3-vl:4b, 3 facts per call, 10 calls (30 slots).
No old-question list in prompt; audit later. Requires num_predict>=8192 / num_ctx>=16384.
"""
import json, os, re, urllib.request, time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)


def load(p): return json.load(open(p, encoding="utf-8"))


def main():
    man = load(os.path.join(HERE, "gate2c_manifest.json")); kb = man["kb"]; by = {x["id"]: x for x in kb}
    v1 = load(os.path.join(HERE, "new_holdout_v1.json")); covered = {x["source_kb_id"] for x in v1["items"]}
    uncovered = [x["id"] for x in kb if x["id"] not in covered]; rest = [x["id"] for x in kb if x["id"] in covered]
    slots = (uncovered + rest)[:24]
    out = []
    for bi in range(0, 24, 3):
        group = slots[bi:bi + 3]
        facts = [{"id": s, "q": by[s]["q"], "a": by[s]["a"]} for s in group]
        prompt = (
            "根据下面3条KB事实，为每个slot写1道新的中文问法。只输出JSON数组，不要解释；每项字段 id,q,a,must_contain,source_kb_id。\n"
            "硬要求：a必须逐字复制；must_contain必须是数组（1到3个词/短语），每项原样出现在a中且不出现在q中；source_kb_id必须填对应slot的id；q不要照抄原KB问法。\n"
            + json.dumps(facts, ensure_ascii=False)
        )
        body = {"model": "qwen3-vl:4b", "prompt": prompt, "stream": False,
                "options": {"num_ctx": 16384, "num_predict": 8192, "temperature": 0.3}}
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read().decode())
        except Exception as e:
            print("CALL_FAIL", bi // 3 + 1, repr(e), flush=True); continue
        txt = d.get("response", "")
        print("batch", bi // 3 + 1, "elapsed", round(time.time() - t, 1), "done", d.get("done"), "reason", d.get("done_reason"),
              "eval", d.get("eval_count"), "resp", len(txt), "think", len(d.get("thinking", "")), flush=True)
        open(os.path.join(HERE, f"qwen_v2_small_b{bi//3+1}_raw.json"), "w", encoding="utf-8").write(
            json.dumps({"response": txt, "thinking": d.get("thinking", ""), "done_reason": d.get("done_reason")}, ensure_ascii=False, indent=1))
        items = None
        try: items = json.loads(txt)
        except Exception:
            m = re.search(r"\[.*\]", txt, re.S)
            if m:
                try: items = json.loads(m.group(0))
                except Exception: items = None
        if not isinstance(items, list):
            print("NO_JSON", bi // 3 + 1, flush=True); continue
        for x in items:
            if not isinstance(x, dict): continue
            sid = x.get("source_kb_id") or (group[0] if len(items) == 1 else None)
            if sid not in group: continue
            q = str(x.get("q", "")).strip(); a = by[sid]["a"]
            if not q: continue
            mc = x.get("must_contain")
            if isinstance(mc, str): mc = [mc]
            if not isinstance(mc, list): mc = []
            mc = [str(m).strip() for m in mc if isinstance(m, str) and str(m).strip()]
            mc = [m for m in mc if m in a and m not in q]
            if not mc:
                # mechanical fallback: a substring of a that is not in q
                cand = []
                for L in (4, 3, 2):
                    for i in range(max(0, len(a) - L + 1)):
                        s = a[i:i + L]
                        if s.strip() and s not in q and s not in cand:
                            cand.append(s)
                    if cand: break
                mc = cand[:1]
            if not mc: continue
            if any(y["source_kb_id"] == sid for y in out): continue
            out.append({"id": f"q2-{len(out)+1:02d}", "q": q, "a": a, "must_contain": mc, "source_kb_id": sid})
        print("total", len(out), flush=True)
    payload = {"version": "diag_deliteral_qwen_v1", "created": "2026-12-22",
               "mark": "诊断卷：本地 Qwen3-VL:4b 生成（普通口语版）；非闸、未预注册；非人审",
               "note": "Qwen3-VL:4b 按 3 facts/批生成；q 来自 Qwen；a 用 KB 逐字；must_contain 经代码校验/归一；待审计后冻结。",
               "kb_source": "教材/qa_短答训练.json", "kb_slots_total": 42, "n_items": len(out), "items": out}
    open(os.path.join(HERE, "diag_deliteral_qwen_v1.json"), "w", encoding="utf-8").write(json.dumps(payload, ensure_ascii=False, indent=1))
    print("WROTE", len(out), [x["source_kb_id"] for x in out], flush=True)


if __name__ == "__main__":
    main()

