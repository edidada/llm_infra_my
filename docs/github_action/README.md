# GitHub Actions 运行记录归档

本目录用于归档 `edidada/llm_infra_my` 每次功能提交触发的 GitHub Actions 运行结论。

## 归档规范

- 每完成一个功能点推送后，在 [CI运行记录.md](CI运行记录.md) 追加一行记录：
  - 日期、commit、workflow、run id、结论（success / failure）、关键日志摘要（测试数、demo 输出要点）、失败原因与修复方式。
- 所有结论必须来自 WSL 中 `gh` 的真实输出，例如：

```bash
GH_TOKEN=$(gh auth token --user edidada) gh run list -R edidada/llm_infra_my --limit 10
GH_TOKEN=$(gh auth token --user edidada) gh run watch <run-id> -R edidada/llm_infra_my --exit-status
GH_TOKEN=$(gh auth token --user edidada) gh run view <run-id> -R edidada/llm_infra_my --log-failed
```

- 版本固定原则见 `AGENTS.md`：写 workflow / Dockerfile / manifest 前执行 `freshpin resolve`，版本号来自解析结果而非记忆。
- 本机不编译；日志与测试结果一律以 Actions 为准。
