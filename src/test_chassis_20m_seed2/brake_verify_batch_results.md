# 手/刹车 · NSML 交叉校验批量（seed2 试验底盘，64 key）

> `brake_verify_batch.py`；从 test_chassis body + 原型小家伙NSML 页表起；取新页去重 key 64 个，每个 key 的 NSML 最新 value 作参照；local full / corrupt 与 NSML 最新比较；**NSML 假定正确；不是训练写门/真值验证器/出厂；不发布**。

## 结果
- n=64
- normal_pass：**63/64（.9844）**
- corrupt_pass（误放行）：**4/64（.0625）**
- 结果 `brake_verify_batch_results.json`

## 边界
- 交叉校验只在 NSML 本身正确时有意义；NSML 错就查不出；
- 10/64? 不，正常 1 个没过；corrupt 4 个被误放行；
- 仍是原型；不是训练写门/真值验证器；面板/真互动/独立语义库/整车仍缺；不发布。
