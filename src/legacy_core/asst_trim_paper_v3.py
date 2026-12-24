# -*- coding: utf-8 -*-
"""asst_trim_paper_v3.py — 按他 03:2x「论文先发后面更新，证据不够的先提都不提」：
把论文四从 v2（含 L0/探针/造句/路线等单 seed 探索性内容）裁成预印本 v1：
只保留有预注册/多 seed 证据的 E1–E4（含 E3s 新种子复测、E3 演化负结果）。
"""
import re

p = r'G:\DSH RUN\v41_nsml_min\_coop\论文草稿-v1-20261221.md'
t = open(p, encoding='utf-8').read()
orig = len(t)

# 1) 头
t = t.replace('**工作稿 v2（论文四） · 2026-12-21 · 内部整理，未投稿**',
              '**预印本 v1（论文四） · 2026-12-21 · 已发布 Zenodo**')

# 2) 摘要删 L0/探针 bullet + 负结果行尾部
t = re.sub(r'\n- \*\*行为线 L0 与留出探针.*?(?=\n\n负结果同册)', '', t, flags=re.S)
t = t.replace('、L0 换问法 0/24、造句不会。', '。')

# 3) 删 5.5/5.6 整块
t = re.sub(r'### 5\.5 L0 行为线.*?(?=---\n\n## 6\. 讨论)', '', t, flags=re.S)

# 4) 6.2 两条替换成一条
old62 = ('- “回忆”的机制只探到一半：留一模态不训 0.727 支持“读法迁移”，但注意力 top-1 仅 27.1%（机会 11.1%）、'
         '对的块份额 11.7%——没看到干净的“一眼找对”；写一次连问第 3 问塌（0.141）；\n'
         '- L0 行为线是**同一套教材**（65 条全对）；换问法留出 **0/24**；造句不会；这两条说明它会背、会读（在给的记忆里），还不会懂话、不会自己造新句；\n')
new62 = ('- 不确定“回忆”是它自己泛化出来的机制，还是任务模板的套路——**未验**'
         '（注意力探针、留出组合泛化、同条件多 seed 对照都没做；不写“会回忆”的结论）；\n')
assert old62 in t
t = t.replace(old62, new62)

# 5) 删 6.3 与 6.5，6.4 改 6.3
t = re.sub(r'### 6\.3 “架构红利”假设.*?(?=### 6\.4 算力)', '', t, flags=re.S)
t = t.replace('### 6.4 算力（估）', '### 6.3 算力（估）')
t = re.sub(r'\n### 6\.5 下一步：先把他养成“12 岁小孩”.*?(?=---\n\n## 7\. 局限)', '', t, flags=re.S)

# 6) 局限 10/11
t = re.sub(r'\n10\. \*\*L0/探针\*\*.*?\n11\. \*\*造句/懂话\*\*.*?\n', '\n', t, flags=re.S)

# 7) 结论
t = t.replace('此外，L0 行为线（129,734 参数，65 条教材全对）证明同一副小权重可跨文字/像素/音符输出；'
              '换问法 0/24 与造句不会划出了“会背/会读 ≠ 会懂/会造”的边界；'
              '留一模态不训 0.727 与写一次连问 1.00/0.75/0.141 是“架构红利”的第一批实测。\n\n', '')
t = t.replace('；离“12 岁小孩”还有 6 件没做（路线见 6.5）', '')

# 8) 附录 A 删新增行
for line in ['- L0 学校：`asst_school_L0_all.py` / `asst_school_L0_all_results.json` / `asst_school_L0_all_weights.pt` / `asst_school_L0_all_sketches.png`\n',
             '- 换问法探针：`asst_prompt_paraphrase_probe.py` / `asst_prompt_paraphrase_probe_results.json`\n',
             '- 红利探针：`asst_dividend_probes.py` + `asst_probe2_merge.py` / `asst_dividend_probes_results.json`\n',
             '- 猫图：`asst_cat_draw.py` / `asst_cat_draw_results.json` / `asst_cat_draw_compare.png`\n',
             '- 造句探针：`asst_sentence_probe.py` / `asst_sentence_probe_results.json`；E5a 论字符 LM 权重 `e5a_l1_char_lm_weights.pt`（`l1_char_lm.py` / `l1_char_lm_results.json`）\n',
             '- 路线：`路线-12岁小孩-20261221.md`\n']:
    assert line in t, line[:40]
    t = t.replace(line, '')

open(p, 'w', encoding='utf-8').write(t)
print('chars', orig, '->', len(t))
for kw in ['L0', '探针', '造句', '12 岁', '12岁', '架构红利', '猫图', '0/24', '0.727', '27.1']:
    print(kw, t.count(kw))
print('--- headings')
for l in t.split('\n'):
    if l.startswith('#'):
        print(l)
