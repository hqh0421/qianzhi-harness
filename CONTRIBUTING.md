# Contributing / 贡献指南

[English](#english) | [简体中文](#简体中文)

## English

Thank you for helping improve Qianzhi-Harness. This independent SDK is licensed under [Apache-2.0](LICENSE); the separate Qianzhi AgentOS platform uses AGPL-3.0-only, and alternative commercial licensing requires a separate written agreement with the applicable rights holders. Contribute only material you have the right to submit under this SDK's license.

### Before starting

- Read the [README](README.md) and [Code of Conduct](CODE_OF_CONDUCT.md).
- Search existing [issues](https://github.com/hqh0421/qianzhi-harness/issues) and pull requests before proposing a change. Discuss significant API changes or dependencies first.
- Use the bug or feature issue templates for ordinary feedback. For suspected vulnerabilities follow [SECURITY.md](SECURITY.md), not a public bug report.

### Local development

Python 3.11+ is required. From your fork or a local clone:

```sh
git clone https://github.com/hqh0421/qianzhi-harness.git
cd qianzhi-harness
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on POSIX shells or `.venv\Scripts\Activate.ps1` in PowerShell, then run:

```sh
python -m pip install -e ".[dev]"
python -m pytest -v
ruff check src tests
```

Tests live in [tests/](tests/). Prefer synthetic inputs, in-memory/temporary SQLite stores and test model adapters; never require live provider credentials or customer data for regression tests. Keep only deterministic, reusable unit, integration, and regression tests in tests/. One-off debugging, exploratory comparisons, ad hoc verification scripts, logs and generated evidence belong outside the repository or in the ignored .local-qa/ directory. The SDK CI matrix covers Python 3.11, 3.12, and 3.13 with base and all extras, plus a disposable PostgreSQL approval integration job; record checks actually executed and any skipped checks in the PR.

### Submitting a pull request

1. Fork the repository and create a focused topic branch from `dev`; see the [branch and release policy](docs/RELEASE.md).
2. Keep the diff small; preserve public API compatibility or document intentional breaking changes. Add regression tests for tool execution, guardrails, checkpoint recovery or profile behavior where relevant.
3. Update affected docs, including both language READMEs if public behavior changes. Avoid internal URLs, keys, private data and generated local artifacts.
4. Run applicable tests/lint and include the actual results in the pull request template. Review changes for permission boundaries, untrusted input, external tool side effects and dependency risk.
5. Submit ordinary changes against `dev`, not `main`. Release PRs target `main` under the documented release gate. Maintainers may request changes; submission does not guarantee merge or a release date.

## 简体中文

感谢参与 Qianzhi-Harness。本独立 SDK 使用 [Apache-2.0](LICENSE) 许可；独立千智 AgentOS 平台采用 AGPL-3.0-only 开源许可，其他商业授权须与相应权利人另行签订书面协议。仅提交你有权按本 SDK 许可证贡献的内容。

### 开始前

- 阅读 [中文 README](README.zh-CN.md) 和 [行为准则](CODE_OF_CONDUCT.md)。
- 提出变更前先检索现有 [Issues](https://github.com/hqh0421/qianzhi-harness/issues) 与 PR。重大 API 变更或新增依赖建议先讨论。
- 普通问题使用缺陷或功能模板；疑似安全漏洞请遵循 [安全政策](SECURITY.md)，不要提交公开缺陷报告。

### 本地开发

需要 Python 3.11+。在 fork 或本地克隆中操作：

```sh
git clone https://github.com/hqh0421/qianzhi-harness.git
cd qianzhi-harness
python -m venv .venv
```

POSIX Shell 执行 `source .venv/bin/activate`，PowerShell 执行 `.venv\Scripts\Activate.ps1` 激活环境，再执行：

```sh
python -m pip install -e ".[dev]"
python -m pytest -v
ruff check src tests
```

测试位于 [tests/](tests/)。优先使用合成输入、内存/临时 SQLite 存储和测试模型适配器，回归测试不应依赖真实服务商凭据或客户数据。tests/ 只保留可重复、可长期维护的单元、集成和回归测试。一次性排障、探索性对照、临时验收脚本、日志与生成证据保留在仓库外或已忽略的 .local-qa/ 目录。SDK CI 矩阵覆盖 Python 3.11、3.12、3.13 的基础及全量可选依赖，以及独立临时 PostgreSQL 审批集成测试，请在 PR 中如实说明已执行和跳过的检查。

### 提交 Pull Request

1. Fork 仓库，从 `dev` 创建独立主题分支；参阅[分支与版本发布规范](docs/RELEASE.md)。
2. 保持改动聚焦；尽量保持公开 API 兼容，有意引入的破坏性变更须明确记录。按需增加工具执行、护栏、检查点恢复或模型档位的回归测试。
3. 更新受影响的文档；若公开行为变化，同步更新两种语言的 README。不要提交内部 URL、密钥、私有数据或本地生成文件。
4. 运行适用的测试与 lint，在 PR 模板中记录实际结果。关注权限边界、不可信输入、外部工具副作用与依赖风险。
5. 普通变更向 `dev` 提交 PR，不直接向 `main` 开发。发布 PR 按门禁合入 `main`。维护者可能要求修改；提交不代表保证合并或确定发布日期。
