# Security policy / 安全政策

[English](#english) | [简体中文](#简体中文)

## English

### Scope and supported versions

This policy covers the public Qianzhi-Harness Python SDK. The package is currently in beta (version 0.2.0 at the time of writing). There is no published long-term support or security-backport schedule. Please report the version or commit you tested; fixes are evaluated against the current default branch.

The SDK's model adapters, tool execution, checkpoint storage and middleware are in scope. The separate Qianzhi platform and third-party model services have their own security and licensing boundaries.

### Reporting a vulnerability

1. If private vulnerability reporting is enabled, use **Report a vulnerability** under the repository's [Security tab](https://github.com/hqh0421/qianzhi-harness/security).
2. If it is unavailable, open a [GitHub issue](https://github.com/hqh0421/qianzhi-harness/issues) asking **only** for a private security reporting channel. Do not include vulnerability details, exploitation steps, secrets, logs or affected private infrastructure in the issue.
3. Once a private channel is established, provide the affected SDK version/commit, Python version, prerequisites, a minimal sanitized reproduction, expected and actual behavior, impact and suggested remediation (if known). Do not send real customer data, credentials or confidential model inputs.

Please test only systems and data you are authorized to access and coordinate disclosure with maintainers before publishing details. Reports are reviewed as maintenance capacity allows; no response-time or remediation SLA is promised.

### Safe integration

The SDK is an in-process library, not an authorization system or sandbox. Host applications must enforce permissions at tool execution, isolate data and secrets, validate tool arguments and side effects, and protect checkpoint databases. Use test doubles or isolated synthetic inputs when assessing model behavior. See [CONTRIBUTING.md](CONTRIBUTING.md) for non-security bugs.

## 简体中文

### 适用范围与支持版本

本政策适用于公开的 Qianzhi-Harness Python SDK。当前软件包处于 Beta 阶段（撰写时版本为 0.2.0），尚无公开的长期支持或安全补丁回补计划。请注明实际测试版本或提交号；修复以当前默认分支为评估基础。

本 SDK 的模型适配器、工具执行、检查点存储及中间件均在政策范围内。独立的千智平台及第三方模型服务拥有各自的安全与授权边界。

### 报告漏洞

1. 若仓库已启用私密漏洞报告，请通过 [Security 页面](https://github.com/hqh0421/qianzhi-harness/security) 的 **Report a vulnerability** 提交。
2. 若该入口不可用，请在 [GitHub Issues](https://github.com/hqh0421/qianzhi-harness/issues) 中**仅询问私密安全报告渠道**。不要在公开 Issue 中披露漏洞细节、利用步骤、密钥、日志或受影响的私有基础设施。
3. 建立私密渠道后，请提供受影响的 SDK 版本/提交号、Python 版本、前提条件、已脱敏的最小复现、预期与实际行为、影响以及可选修复建议。请勿发送真实客户数据、凭据或保密模型输入。

请仅测试获授权的系统与数据，并与维护者协调漏洞披露。报告将根据维护资源安排处理，不承诺响应或修复时限。

### 安全集成

本 SDK 是进程内库，不是权限系统或沙箱。宿主应用须在工具执行环节实施授权，隔离数据和密钥，校验工具参数及副作用，并保护检查点数据库。评估模型行为时请使用测试替身或隔离的合成输入。普通缺陷请参阅 [贡献指南](CONTRIBUTING.md)。
