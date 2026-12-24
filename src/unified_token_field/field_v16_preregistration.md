# 预注册 · 统一场 v16（数学原子：一位加法 mod 10）

日期：2026-12-23（运行前写定）
目的：用已建的数学原子（数字 0..9、加号、等号）在统一场里做一次**算术规则**训练/留出测试：输入 `a + b =`，输出 `(a+b) mod 10` 的数字 token；不使用文字 caption/教师/页表。
词元：`math.symbol.0..9`（xiangyuan code 0..9）、`math.operator.00`（+，code 10）、`math.operator.04`（=，code 14）；目标为 digit token 0..9（token id = OFFSET.xiangyuan + digit）；全部 flat field。
数据：100 个 (a,b) 对；按固定规则留出 20 个（a*10+b 的个位? 用 deterministic list: holdout = pairs where (a*7+b*13)%5==0，共 20）；train 80；无 caption。
模型：`FieldModel`（共享 embedding + 1 层 GRU d=48；188,272 参数；vocab 1792）；不训练/不调用 NSML。
训练：3 seeds 20262301/02/03；800 步；batch 32；Adam .002；clip 1.0；CE next token on final `=` position。
评测：固定 20 个 holdout 对 + 80 train 对；报告 holdout/train accuracy；随机基线 .1；通过：holdout acc 均值 >= .80 且每 seed >= .70；无 NaN。
边界：一位加法 **mod 10** 的玩具算术；不是完整数学/多位数/进位/证明，不是完整 T2/T3/T4/T5/能力/整车；不发布。失败照报。
