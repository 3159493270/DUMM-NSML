# -*- coding: utf-8 -*-
"""Build the first seed of 相元 atomic tables (not a full math/language/multimodal corpus).
Strict rule: every row is one atom; composite rules/courses/whole texts/cases are excluded.
Frontier domains are tracked in coverage_math.json; they are NOT claimed complete."""
import json, os, pathlib

HERE = pathlib.Path(__file__).resolve().parent
TODAY = "2026-12-23"

def row(id_, domain, kind, name, statement, status="seed", source="basic definition", notes=""):
    return {"id": id_, "domain": domain, "modality": domain, "kind": kind, "name": name,
            "statement": statement, "atomic": True, "can_split_into": [],
            "status": status, "source": source, "source_ref": "", "notes": notes, "date": TODAY}

# ---------- math: smallest symbols/operators and atomic laws ----------
math = []
for d in "0123456789":
    math.append(row(f"math.symbol.{d}", "math", "symbol", d, f"数字符号 {d}（最小数值按键）"))
ops = [("+", "加法算符"), ("-", "减法算符"), ("*", "乘法算符"), ("/", "除法算符"),
       ("=", "等号"), ("!=", "不等号"), ("<", "小于"), (">", "大于"), ("<=", "小于等于"),
       (">=", "大于等于"), ("^", "幂"), ("sqrt", "平方根"), ("sum", "求和"), ("prod", "求积"),
       ("int", "积分"), ("partial", "偏导"), ("nabla", "梯度/算子"), ("lim", "极限"),
       ("in", "属于"), ("subset", "包含于"), ("cup", "并"), ("cap", "交"), ("forall", "全称量词"),
       ("exists", "存在量词"), ("to", "映射箭头"), ("Rightarrow", "蕴含"), ("neg", "否定"),
       ("land", "合取"), ("lor", "析取"), ("inf", "无穷"), ("pi", "圆周率"), ("e", "自然常数"),
       ("i", "虚数单位"), ("mod", "同余/模")]
for i, (sym, desc) in enumerate(ops):
    math.append(row(f"math.operator.{i:02d}", "math", "operator", sym, f"最小{desc}符号 {sym}"))

laws = [
    ("add_zero", "a + 0 = a", "加法零元律"),
    ("add_assoc", "(a + b) + c = a + (b + c)", "加法结合律"),
    ("add_comm", "a + b = b + a", "加法交换律"),
    ("mul_one", "a * 1 = a", "乘法单位律"),
    ("mul_zero", "a * 0 = 0", "乘法零元律"),
    ("mul_assoc", "(a * b) * c = a * (b * c)", "乘法结合律"),
    ("mul_comm", "a * b = b * a", "乘法交换律"),
    ("distrib", "a * (b + c) = a*b + a*c", "乘法对加法分配律"),
    ("add_inverse", "a + (-a) = 0", "加法逆元律"),
    ("mul_inverse", "a * a^-1 = 1 (a != 0)", "乘法逆元律（非零）"),
    ("eq_subst", "a = b 且 P(a) -> P(b)", "等号替换规则"),
    ("eq_trans", "a = b 且 b = c -> a = c", "等号传递规则"),
    ("order_trans", "a <= b 且 b <= c -> a <= c", "序关系传递规则"),
    ("order_antisym", "a <= b 且 b <= a -> a = b", "序关系反对称规则"),
    ("modus_ponens", "P -> Q 且 P 为真 -> Q 为真", "肯定前件式（推理规则）"),
    ("univ_inst", "forall x P(x) -> P(t)", "全称实例化规则"),
    ("exist_gen", "P(t) -> exists x P(x)", "存在推广规则"),
    ("induction", "P(0) 且 (P(n)->P(n+1)) -> forall n P(n)", "自然数数学归纳法（规则模式）"),
    ("limit_def", "lim_{x->a} f(x)=L 的 epsilon-delta 定义", "极限定义（候选原子，待审）"),
    ("derivative_def", "f'(a)=lim_{h->0}(f(a+h)-f(a))/h", "导数定义（候选原子，待审）"),
    ("integral_def", "Riemann 积分上/下和极限定义", "积分定义（候选原子，待审）"),
    ("group_axioms", "群四公理：封闭、结合、单位元、逆元", "群公理（候选原子，待审）"),
    ("topology_axioms", "拓扑开集公理：空全集、任意并、有限交", "拓扑开集公理（候选原子，待审）"),
    ("category_axioms", "范畴：对象、态射、复合、单位态射", "范畴公理（候选原子，待审）"),
]
for i, (slug, stmt, name) in enumerate(laws):
    status = "frontier_candidate" if i >= 18 else "seed"
    notes = "需拆/审：确认是否不可再分" if status == "frontier_candidate" else ""
    math.append(row(f"math.law.{slug}", "math", "law" if i < 18 else "rule", name, stmt,
                    status=status, source="数学公理/定义/推理规则（种子）", notes=notes))

# ---------- language: smallest units and candidate rules; prose/poetry are feed, not atoms ----------
lang = []
for ch in "的了你我在是不人天地日月山水风花雪诗词文":
    lang.append(row(f"lang.grapheme.{ord(ch):x}", "language", "grapheme", ch,
                    f"最小字形/字单位：{ch}（词典与语料中的原子字）", status="seed",
                    source="字表/词典（种子）", notes="字义/词义以词典喂料；字本身不是整词解释"))
lang_rules = [
    ("sv", "主谓关系", "主语 + 谓语构成陈述基本关系"),
    ("attr", "定中关系", "修饰语 + 中心语构成定中关系"),
    ("vo", "动宾关系", "动词 + 宾语构成动宾关系"),
    ("adv", "状中关系", "状语 + 中心语构成状中关系"),
    ("coord", "并列关系", "两个同级成分并列"),
    ("tone_pingze", "平仄交替", "近体诗句内平仄交替规则（候选，需按诗体细化）"),
    ("rhyme", "押韵", "句尾韵脚相押规则（候选，需按韵书/诗体细化）"),
    ("parallel", "对仗", "对偶句词性、结构对应的规则（候选，需细化）"),
    ("qicheng", "起承转合", "诗文章法四段关系（候选；可能为复合规则，待拆）"),
    ("ziyi", "字—义项对应", "字/词形与词典义项的对应关系（词典喂料，待拆）"),
]
for i, (slug, name, stmt) in enumerate(lang_rules):
    lang.append(row(f"lang.rule.{slug}", "language", "rule", name, stmt,
                    status="needs_review" if slug in ("tone_pingze", "rhyme", "parallel", "qicheng", "ziyi") else "seed",
                    source="语法/诗律/词典（种子）", notes="词典/散文/诗词是喂料；此表只收最小单位/规则"))

# ---------- multimodal: native primitives (no captions); all candidate ----------
mm = []
items = [
    ("image", "patch", "图像 patch", "图像局部块的原始特征单位（不来自文字描述）"),
    ("image", "luma", "亮度", "像素/块亮度原语"),
    ("image", "edge", "边缘方向", "块内梯度方向原语"),
    ("image", "hue", "色相", "颜色色相原语"),
    ("image", "contrast", "对比度", "局部明暗差原语"),
    ("graphic", "point", "点", "向量图形的点原语（坐标量化）"),
    ("graphic", "line", "线段", "向量图形的线段原语"),
    ("graphic", "curve", "曲线", "贝塞尔/参数曲线原语"),
    ("graphic", "fill", "填充", "封闭图形填充原语"),
    ("graphic", "layer", "图层顺序", "图层前后关系原语"),
    ("graphic", "transform", "仿射变换", "平移/旋转/缩放原语"),
    ("audio", "sample", "波形采样", "原始音频采样单位"),
    ("audio", "frame_energy", "帧能量", "短时能量原语"),
    ("audio", "zero_crossing", "过零率", "波形过零原语"),
    ("audio", "pitch", "音高", "基频原语"),
    ("audio", "onset", "起音", "起始时间原语"),
    ("video", "frame", "帧", "原始视频帧单位"),
    ("video", "motion", "运动", "相邻帧运动/位移原语"),
    ("video", "cut", "镜头切换", "帧间突变原语"),
    ("video", "audio_track", "音轨", "视频绑定音轨原语"),
]
for i, (mod, slug, name, stmt) in enumerate(items):
    mm.append(row(f"{mod}.primitive.{slug}", "multimodal", "primitive", name, stmt,
                  status="candidate", source="原生模态最小单位（待定稿）",
                  notes=f"modality={mod}; 不用文本描述；码本/量化器待定"))

coverage = {
    "note": "全量是目标不是现状；下列是数学原子表的覆盖台账。seed=已有种子；partial=部分；not_started=未开始；frontier_candidate=只有候选、待审。不得把 not_started 写成已完成。",
    "domains": [
        {"domain": "算术/初等代数", "status": "seed", "notes": "数字/算符/初等定律种子"},
        {"domain": "数系与数论", "status": "not_started", "notes": "需补数系定义、整除/同余/素数等原子"},
        {"domain": "集合与逻辑", "status": "partial", "notes": "已有量词/推理规则种子"},
        {"domain": "微积分/实分析", "status": "partial", "notes": "极限/导数/积分只有候选定义"},
        {"domain": "线性代数", "status": "not_started", "notes": "向量/矩阵/线性映射待列"},
        {"domain": "概率统计", "status": "not_started", "notes": "样本空间/概率公理/随机变量待列"},
        {"domain": "抽象代数", "status": "partial", "notes": "群公理候选；环/域/模待列"},
        {"domain": "拓扑与几何", "status": "partial", "notes": "拓扑公理候选；几何公理待列"},
        {"domain": "微分方程/动力系统", "status": "not_started", "notes": "待列"},
        {"domain": "复分析/泛函分析", "status": "not_started", "notes": "待列"},
        {"domain": "范畴论/同调代数", "status": "partial", "notes": "范畴公理候选"},
        {"domain": "代数几何/前沿方向", "status": "not_started", "notes": "前沿定义/公理需逐条来源核验，不得凭印象写"},
    ],
}
feeds = {
    "note": "这些是喂料/案例，不是相元；相元只从其中拆出不可再分的基本单位/规则。",
    "language": [
        {"kind": "dictionary", "name": "词典/字典", "use": "字/词/义项/词性/句法的原子抽取", "status": "待接入/待拆"},
        {"kind": "prose", "name": "散文", "use": "语料/世面/案例；不直接当相元", "status": "待接入"},
        {"kind": "poetry", "name": "诗词", "use": "语料/案例；可抽出格律规则候选", "status": "待接入"},
    ],
    "multimodal": [
        {"modality": "image", "feed": "原始像素/图像块", "not_text_caption": True},
        {"modality": "graphic", "feed": "向量图形命令/路径/颜色/图层", "not_text_caption": True},
        {"modality": "audio", "feed": "原始波形/频谱/音频 codec tokens", "not_text_caption": True},
        {"modality": "video", "feed": "原始帧/帧间运动/音轨", "not_text_caption": True},
    ],
}

(HERE / "math_atoms.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in math) + "\n", encoding="utf-8")
(HERE / "language_atoms.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lang) + "\n", encoding="utf-8")
(HERE / "multimodal_atoms.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in mm) + "\n", encoding="utf-8")
(HERE / "coverage_math.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=1), encoding="utf-8")
(HERE / "feeds.json").write_text(json.dumps(feeds, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"math": len(math), "language": len(lang), "multimodal": len(mm)}, ensure_ascii=False))
