# 验证任务与复现提交

这是 Gate 2 的提交区。每个新任务/复现放一个目录：

```
verify/challenges/<your-github-handle>/<short-topic>/
  README.md
  prereg.md        # 问题、判据、失败条件（可先写）
  run.py           # 可重跑入口（或命令）
  cases.jsonl      # 至少 10 条（新验证任务）
  results.json     # 实际输出/失败
  limitation.md    # 没证明什么
```

## 模板

复制 [TEMPLATE.md](TEMPLATE.md) 或直接用 issue 模板。

## 规则

- 公开仓不放 raw 考试答案 key；需要 hidden 的，用 hash/生成器描述，由维护者复核；
- 不能改旧论文数字/裁定；
- 新训练/新模型标为外部实验，不冒充冻结主线结果；
- 负结果可提交，但要有明确判据和证据；
- 至少 10 条用例（新验证任务），或 3 seeds（复现/外部实验）；
- 不能硬编码答案、复制结果、伪造日志；
- 必须能在一台普通 CPU 机器上跑 Gate 1；重任务在说明里写清硬件与耗时。
