# -*- coding: utf-8 -*-
"""生成 L1e 训练增强问法：从课程 42 + probe 24 做规则换问法；过滤冻结留出重复/OOV；不改冻结文件。"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); TEACH = os.path.join(ROOT, "教材")
V = json.load(open(os.path.join(HERE, "asst_school_L0_all_vocab.json"), encoding="utf-8"))["vocab"]


def load(fn, key):
    return [{"id": x.get("id", ""), "prompt": x["q"], "answer": x["a"]} for x in json.load(open(os.path.join(TEACH, fn), encoding="utf-8"))[key]]


def variants(q, a):
    out = []
    # 礼貌/语境前缀
    for pre in ("请问", "小家伙，", "请告诉我，", "我问你，"):
        s = pre + q
        if set(s + a) <= set(V): out.append((s, a))
    # X是谁？ -> 谁是X？
    if q.endswith("是谁？") and len(q) > 3:
        s = "谁是" + q[:-3] + "？"
        if set(s + a) <= set(V): out.append((s, a))
    # X是什么？ -> 什么是X？
    if q.endswith("是什么？") and len(q) > 4:
        s = "什么是" + q[:-4] + "？"
        if set(s + a) <= set(V): out.append((s, a))
    # 后缀“呢”
    s = q[:-1] + "呢？"
    if set(s + a) <= set(V): out.append((s, a))
    # 重复问法 + 请回答
    s = q[:-1] + "，请回答。"
    if set(s + a) <= set(V): out.append((s, a))
    return out


def main():
    base = load("qa_短答训练.json", "items")  # 只用课程生成增强；probe 留作动态纠错探针
    holdout = {x["q"] for x in json.load(open(os.path.join(TEACH, "qa_留出.json"), encoding="utf-8"))["questions"]}
    seen = set(); items = []
    for x in base:
        if x["prompt"] not in seen and x["prompt"] not in holdout:
            seen.add(x["prompt"]); items.append({"id": x["id"] or f"base-{len(items)}", "prompt": x["prompt"], "answer": x["answer"], "kind": "base"})
    for x in base:
        for i, (q, a) in enumerate(variants(x["prompt"], x["answer"])):
            if q in seen or q in holdout: continue
            if not (set(q + a) <= set(V)): continue
            seen.add(q); items.append({"id": f"{x['id']}-v{i}", "prompt": q, "answer": a, "kind": "variant"})
    out = {"note": "L1e 训练增强问法（规则生成；过滤冻结留出重复与 OOV；不改冻结文件；非泛化指标）",
           "n_base": len(base), "n_total": len(items), "variants": sum(1 for x in items if x["kind"] == "variant"), "items": items}
    json.dump(out, open(os.path.join(TEACH, "qa_paraphrase_train.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("n_base", "n_total", "variants")}, ensure_ascii=False))
    print("oov", sorted({c for x in items for c in x["prompt"] + x["answer"] if c not in V}), "dup_hold", len(({x["prompt"] for x in items} & holdout)))


if __name__ == "__main__":
    main()
