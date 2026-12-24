# 预注册 · 统一场 v14（真实词典字形→拼音声母的读/写 toy）

日期：2026-12-23（运行前写定）
目的：把已解析的**真实语言喂料**（CC-CEDICT 拼音 + 语言原子种子）接进统一场读/写训练：key = 种子字形 key（text 语言的 20 个键 token），value = 该字在 CEDICT 里的拼音声母（音段候选 atom token，xiangyuan）；不引入 caption/教师，无页表。
数据：`相元_原子表_v2/language_atoms.jsonl` 的 20 个字形种子；对每个字形在 `language_feed_v0/cedict_entries.jsonl.gz` 取第一条 pinyin，用 `build_phonology.parse_syllable` 取声母；只保留能解析出声母的字；value=该声母在 `language_phonology_atoms.jsonl` 中的 atom token（math 68 + math_ext 30 + language 30 + multimodal 20 = 148 起点，phonology 66）；**字形键 token 用 text 语言的 20 个键码，不是完整 Unicode 字符**；声母值来自真实词典。
任务：每 episode 取 4 个不同字形键；序列 `(key, value_phoneme) × 4` + `?` text byte + query key；预测 query 的声母 token；同场、无页表、无 caption/教师。
模型：`LanguageDynamicReadModel` = 通用 mask 读（key mask=text，pos<L-2）+ fast/slow + read/write 头；370,944 参数。
训练/评测：3 seeds 20262001/02/03；800 步；batch 32；Adam .002；clip 1.0；loss=CE(read)+CE(write)；fast 每步、slow 每 100 步 + 结束；固定 200 episode；随机基线=1/可用声母数；通过：read/write 均值 >=.80 且每 seed >=.70；无 NaN。
写回：40 episode；write_conf>=.90；同场追加声母 token + `?` + 下一个 key；下一轮 read；state_dict 重载。
边界：字形→真实声母的 toy 记忆；字形 token 是 key 编码非真实 Unicode；不是完整 T2/T3/T4/T5、语言理解、能力或整车；不发布。失败照报。
