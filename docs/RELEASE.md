# Branch and release policy / 分支与版本发布规范

**English** | [简体中文](#简体中文)

## English

### Branches

- `main`: stable, verified source line. Promote a reviewed and tested candidate here; do not develop unverified features directly on `main`.
- `dev`: integration line for ongoing development. Create `feature/<topic>` or `fix/<topic>` branches from `dev`; open focused PRs back to `dev`. A `release/<version>` branch is optional for stabilization.
- Urgent fixes may use a `hotfix/<topic>` branch from `main`; verify through review and checks, then integrate the fix back into `dev`.

Keep GitHub and Gitee corresponding branches synchronized by ordinary fast-forward operations or reviewed merges. Never force-push, rewrite shared history, remove a tag or overwrite someone else's work to resolve divergence. Stop and review conflicts. A successful dev push does not itself authorize promotion to main.

### Versions and tags

The package version is declared in [pyproject.toml](../pyproject.toml), using Python’s PEP 440 version syntax and major/minor/patch semantics:

- Increase **major** for incompatible public API changes, **minor** for backward-compatible features, **patch** for compatible fixes.
- Development metadata may use a PEP 440 suffix (for example `0.5.0.dev1`) for local/CI package builds. Identify iterations by commit SHA and PR; do not create routine dev/RC tags, GitHub/Gitee Releases or PyPI uploads. Reserve publishing for a verified stable version.
- A stable version and annotated tag (for example `0.4.0` / `v0.4.0`) are reserved for a candidate that has passed the release gate. The tag must match the package metadata and point to the exact verified main commit.
- Tags are immutable once shared. If a tagged stable build needs a fix, advance the version rather than move, delete or reuse the tag. Existing historical development tags and releases remain immutable; do not publish new development or RC releases.

### Promotion and verification

1. Review the changes and open a release PR from `dev` (or the stabilization branch) to `main`.
2. Build an installable wheel from the exact candidate; verify its version and file contents; run clean-install tests on supported Python versions, relevant protocol examples and actual database integration when affected.
3. Confirm applicable CI checks, security and permission boundaries, dependency risks, compatibility, and documentation. Document failures and optional skips separately; a green unrelated check does not replace an applicable gate.
4. After authorized promotion, verify the actual main commit and tag target on GitHub, Gitee and the maintained local checkout. Do not publish a stable tag, package or release while the candidate is unverified. Repository settings may provide additional enforced protections; this document does not itself configure them.

See [CONTRIBUTING.md](../CONTRIBUTING.md) for ordinary development and [SECURITY.md](../SECURITY.md) for vulnerability reporting.

## 简体中文

### 分支

- `main`：稳定、已经验收的主线。仅将经过审查和测试的候选合入，不直接在 `main` 开发未验收功能。
- `dev`：日常开发集成线。从 `dev` 创建 `feature/<主题>` 或 `fix/<主题>` 分支，聚焦变更并通过 PR 合回 `dev`。需要集中稳定化时可创建 `release/<版本>`。
- 紧急修复可从 `main` 创建 `hotfix/<主题>`，经审查与验证后合入，并把修复同步回 `dev`。

GitHub、Gitee 对应分支应通过普通快进或经过审查的合并保持同步。禁止强推、重写共享历史、删除标签或为解决分歧覆盖他人工作；遇到冲突应暂停审查。成功推送 `dev` 本身不代表批准发布到 `main`。

### 版本与标签

包版本在 [pyproject.toml](../pyproject.toml) 中声明，使用 Python PEP 440 版本语法及主版本、次版本、修订版本语义：

- **主版本**用于不兼容的公开 API 变更，**次版本**用于向后兼容的新功能，**修订版本**用于兼容性修复。
- 开发元数据可使用 PEP 440 后缀（例如 `0.5.0.dev1`）用于本地/CI 安装包验收；以 commit SHA 和 PR 标识开发迭代，不例行创建 dev/RC 标签，不发 GitHub/Gitee Release，也不上传 PyPI。仅验收通过的稳定版本正式发布。
- 稳定版本与带注释标签（例如 `0.4.0` / `v0.4.0`）仅用于通过发布门禁的候选，标签须与包元数据版本一致并指向精确验收的 main 提交。
- 已共享标签不可变；稳定版若发现问题应递增版本并新建标签，不移动、删除或复用旧标签。既有历史开发标签和发布记录保持不可变；不新增开发或 RC Release。

### 合入与验收

1. 审查变更，从 `dev` 或稳定化分支向 `main` 提交发布 PR。
2. 基于精确候选构建可安装的 wheel，核对版本、文件内容；在支持的 Python 版本中做干净安装测试。涉及协议或数据库时，运行适用的示例与真实数据库集成测试。
3. 确认适用的 CI、安全权限边界、依赖风险、兼容性和文档。失败和可选跳过项须单独说明，不用无关检查代替应有门禁。
4. 发布获得授权后，验证 GitHub、Gitee 及维护中的本地检出所指的 main 提交与标签目标。未经验证的候选不发布正式标签、软件包或 Release。仓库设置可能进一步强制保护规则，本指南本身不修改这些设置。

日常开发请参阅[贡献指南](../CONTRIBUTING.md)，漏洞报告请遵循[安全政策](../SECURITY.md)。
