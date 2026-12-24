# -*- coding: utf-8 -*-
import os
src = open(r'G:\DSH RUN\v41_nsml_min\_coop\asst_school_L0_all.py', encoding='utf-8').read()
src = src.replace('ROOT = os.path.dirname(HERE)\nTEACH = os.path.join(ROOT, "教材")', 'TEACH = os.path.join(HERE, "data")')
src = src.replace('OUT_W = os.path.join(HERE, "asst_school_L0_all_weights.pt")', 'OUT_W = os.path.join(HERE, "retrained_L0_weights.pt")')
src = src.replace('OUT_V = os.path.join(HERE, "asst_school_L0_all_vocab.json")', 'OUT_V = os.path.join(HERE, "retrained_L0_vocab.json")')
src = src.replace('OUT_R = os.path.join(HERE, "asst_school_L0_all_results.json")', 'OUT_R = os.path.join(HERE, "retrained_L0_results.json")')
src = src.replace('OUT_SK = os.path.join(HERE, "asst_school_L0_all_sketches")', 'OUT_SK = os.path.join(HERE, "retrained_sketches")')
src = src.replace('cc.save(os.path.join(HERE, "asst_school_L0_all_sketches.png"))', 'cc.save(os.path.join(HERE, "retrained_sketches.png"))')
src = src.replace('"""asst_school_L0_all.py — 小家伙上学 day1（合并版 L0 行为线）：',
                  '"""train.py — 小家伙 v0.1 后训练/复训脚本（L0 行为线；从本包 data/ 教，输出 retrained_*，不覆盖原权重）：')
out = r'G:\DSH RUN\v41_nsml_min\paper4_submission\小家伙-v0.1\train.py'
open(out, 'w', encoding='utf-8').write(src)
print('wrote', out, len(src))
