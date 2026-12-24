# -*- coding: utf-8 -*-
"""qwen_make_holdout_v3_deliteral.py: Qwen3-VL:4b de-literal fresh holdout v3.
24 one-fact requests, 4 concurrent; response JSON; code fills a/source/must.
"""
import json, os, re, urllib.request, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def one_fact(fact):
    sid = fact["id"]
    prompt = (
        "根据下面这条KB事实，写1道绕开字面的新中文问法。硬要求：不要照抄原问，问句里不能出现原问里任意连续2个字；"
        "不要出现答案里的词；用同义/作用/关系/场景来问；只输出JSON数组，不要解释；每项字段 id,q,a,must_contain,source_kb_id；"
        "a逐字复制；must_contain为数组（1到3个词/短语），每项在a中且不在q中；source_kb_id填该slot。\n"
        + json.dumps([fact], ensure_ascii=False)
    )
    body = {"model": "qwen3-vl:4b", "prompt": prompt, "stream": False,
            "options": {"num_ctx": 8192, "num_predict": 8192, "temperature": 0.5}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read().decode())
        txt = d.get("response", "")
        print("call", sid, "elapsed", round(time.time() - t, 1), "reason", d.get("done_reason"),
              "resp", len(txt), "think", len(d.get("thinking", "")), flush=True)
        items = None
        try: items = json.loads(txt)
        except Exception:
            m = re.search(r"\[.*\]", txt, re.S)
            if m:
                try: items = json.loads(m.group(0))
                except Exception: items = None
        if not isinstance(items, list) or not items:
            return {"sid": sid, "ok": False, "raw": txt}
        x = items[0]
        q = str(x.get("q", "")).strip()
        if not q: return {"sid": sid, "ok": False, "raw": txt}
        return {"sid": sid, "ok": True, "q": q, "raw": txt}
    except Exception as e:
        return {"sid": sid, "ok": False, "err": repr(e)}


def main():
    man = json.load(open(os.path.join(HERE, "gate2c_manifest.json"), encoding="utf-8"))
    kb = {x["id"]: x for x in man["kb"]}
    # use 24 slots: the same source slots as manual diagnostic, fresh questions
    diag = json.load(open(os.path.join(HERE, "diag_deliteral_manual_v1.json"), encoding="utf-8"))
    slots = [x["source_kb_id"] for x in diag["items"]]
    facts = [{"id": s, "q": kb[s]["q"], "a": kb[s]["a"]} for s in slots]
    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(one_fact, facts))
    items = []
    for r in res:
        if not r.get("ok"): continue
        s = r["sid"]; a = kb[s]["a"]; q = r["q"]
        mc = []
        for L in (4, 3, 2):
            for i in range(max(0, len(a) - L + 1)):
                ss = a[i:i + L]
                if ss.strip() and ss not in q and ss not in mc: mc.append(ss)
            if mc: break
        mc = mc[:2] or ([a] if a not in q else [])
        if not mc: continue
        items.append({"id": f"v3-{len(items)+1:02d}", "q": q, "a": a, "must_contain": mc, "source_kb_id": s})
    payload = {"version": "new_holdout_v3_qwen",
               "created": "2026-12-22",
               "mark": "本地 Qwen3-VL:4b 生成，去字面问法；24 条单事实并发请求；用户授权 Qwen 出卷；非人审；不是 Gate2c v2",
               "note": "Qwen3-VL:4b 去字面出卷；q 来自 Qwen；a 用 KB 逐字；must_contain 经代码校验/归一；B 预检前未使用。",
               "kb_source": "教材/qa_短答训练.json", "kb_slots_total": 42, "n_items": len(items), "items": items}
    open(os.path.join(HERE, "new_holdout_v3_qwen_deliteral.json"), "w", encoding="utf-8").write(json.dumps(payload, ensure_ascii=False, indent=1))
    print("WROTE", len(items), "ok", sum(1 for r in res if r.get("ok")), "failed", [r.get("sid") for r in res if not r.get("ok")], flush=True)


if __name__ == "__main__":
    main()
