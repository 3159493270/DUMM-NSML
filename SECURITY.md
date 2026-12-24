# 安全策略

## 不要提交到公开仓库

- 私钥、API token、Cookie、密码、Zenodo/GitHub 凭据；
- 未脱敏的考试答案 key、隐藏验证 seeds；
- 真实线上服务地址/后台口令；
- 他人的隐私信息。

## 漏洞与敏感问题

- **不要在公开 issue 里贴利用细节、token 或隐私数据**；
- 用 GitHub 的 Security Advisory（仓库 Security 页）私下报告，或联系维护者 RabbitEarl（见 [CONTACT.md](CONTACT.md)）；
- 提供：影响范围、复现步骤、最小证据、建议修复；
- 这是研究仓库，不承诺线上 SLA；但会认真处理凭据/隐私/越权问题。

## 验证门槛与“作弊”

发现有人硬编码答案、绕过 Gate、污染 hidden 评测、冒充他人结果：

- 保留 commit/issue 链接和证据；
- 在 issue 里说明（不要公开 secret）；
- 维护者会撤销相关结果与权限。
