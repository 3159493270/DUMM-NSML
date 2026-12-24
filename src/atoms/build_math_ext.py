# -*- coding: utf-8 -*-
"""Math atom extension v2: add atomic axioms/laws/definitions for uncovered domains.
All new rows are candidates/needs_review; no claim of full math to frontier."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
DATE = "2026-12-23"

rows = [
 ("divisibility", "law", "整除定义", "a | b iff exists k in Z: b = a*k"),
 ("gcd", "law", "最大公因数定义", "gcd(a,b) = max{d: d|a and d|b}"),
 ("prime", "law", "素数定义", "p 素数 iff p>1 且 p 的正因数只有 1 和 p"),
 ("congruence", "law", "同余定义", "a ≡ b (mod n) iff n | (a-b)"),
 ("division_alg", "law", "带余除法", "a = q*n + r with 0 <= r < n (a,n in Z, n>0)"),
 ("vec_add_comm", "law", "向量加法交换律", "u + v = v + u"),
 ("vec_add_assoc", "law", "向量加法结合律", "(u + v) + w = u + (v + w)"),
 ("vec_zero", "law", "向量零元律", "v + 0 = v"),
 ("vec_inv", "law", "向量加法逆元律", "v + (-v) = 0"),
 ("scalar_dist_vec", "law", "数乘对向量加法分配律", "c*(u+v) = c*u + c*v"),
 ("scalar_dist_scalar", "law", "数乘对数加法分配律", "(c+d)*v = c*v + d*v"),
 ("scalar_assoc", "law", "数乘结合律", "c*(d*v) = (c*d)*v"),
 ("scalar_one", "law", "数乘单位律", "1*v = v"),
 ("ring_add_comm", "law", "环加法交换律", "a + b = b + a"),
 ("ring_add_assoc", "law", "环加法结合律", "(a+b)+c = a+(b+c)"),
 ("ring_add_zero", "law", "环加法零元律", "a + 0 = a"),
 ("ring_add_inv", "law", "环加法逆元律", "a + (-a) = 0"),
 ("ring_distrib", "law", "环乘法分配律", "a*(b+c) = a*b + a*c"),
 ("field_mul_inv", "law", "域乘法逆元律", "a != 0 -> exists a^-1: a*a^-1 = 1"),
 ("prob_nonneg", "law", "概率非负公理", "P(A) >= 0"),
 ("prob_norm", "law", "概率归一公理", "P(Omega) = 1"),
 ("prob_add", "law", "概率可列可加公理", "A_i 两两不交 -> P(union A_i) = sum P(A_i)"),
 ("cond_prob", "law", "条件概率定义", "P(A|B) = P(A∩B)/P(B) for P(B)>0"),
 ("random_var", "law", "随机变量定义", "随机变量是从样本空间到实数的可测函数"),
 ("continuity", "law", "函数连续性 epsilon-delta 定义", "forall eps>0 exists delta>0: |x-a|<delta -> |f(x)-f(a)|<eps"),
 ("cauchy_seq", "law", "Cauchy 列定义", "forall eps>0 exists N: m,n>=N -> |a_m-a_n|<eps"),
 ("open_cont", "law", "开集连续性定义", "f continuous iff preimage of every open set is open"),
 ("univ_gen", "rule", "全称推广规则", "from P(x) for arbitrary x, infer forall x P(x)"),
 ("exist_inst", "rule", "存在实例化规则", "from exists x P(x), for fresh c infer P(c)"),
 ("compact_def", "law", "紧致性定义", "space compact iff every open cover has a finite subcover"),
]
out = []
for slug, kind, name, stmt in rows:
    out.append({"id": "math.ext." + slug, "domain": "math", "modality": "math", "kind": kind,
                "name": name, "statement": stmt, "atomic": True, "can_split_into": [],
                "status": "needs_review", "source": "standard axiom/definition/theorem (source ref pending)",
                "source_ref": "", "notes": "candidate; source verification/decomposition pending; not full frontier coverage",
                "date": DATE})
with open(HERE / "math_atoms_ext.jsonl", "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
cov = {
    "note": "Extension coverage, not full. All new rows needs_review; sources still pending.",
    "domains": [
        {"domain": "算术/初等代数", "status": "seed", "notes": "原有 68 原子种子"},
        {"domain": "数论", "status": "partial", "notes": "整除/gcd/素数/同余/带余除法；合法性与更深定理未核"},
        {"domain": "线性代数", "status": "partial", "notes": "向量空间加法/数乘公理；矩阵/张量待列"},
        {"domain": "抽象代数", "status": "partial", "notes": "环/域公理扩展；群/模/理想待列"},
        {"domain": "概率统计", "status": "partial", "notes": "概率三公理/条件概率/随机变量定义；统计待列"},
        {"domain": "分析", "status": "partial", "notes": "连续/Cauchy/开集连续性；更前沿待列"},
        {"domain": "逻辑", "status": "partial", "notes": "全称推广/存在实例化；证明论/模型论待列"},
        {"domain": "拓扑", "status": "partial", "notes": "紧致性定义；更多定义待列"},
        {"domain": "几何/微分几何", "status": "not_started", "notes": "未开始"},
        {"domain": "微分方程/动力系统", "status": "not_started", "notes": "未开始"},
        {"domain": "复分析/泛函分析", "status": "not_started", "notes": "未开始"},
        {"domain": "范畴论/同调代数", "status": "partial", "notes": "原有范畴公理候选"},
        {"domain": "代数几何/前沿方向", "status": "not_started", "notes": "未开始；不得假称全量"},
    ],
}
(HERE / "coverage_math_v2.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"ext_atoms": len(out)}, ensure_ascii=False))
