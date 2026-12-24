---
name: eval-platform
description: >-
  Operates the eval-platform backend via the `evalctl` CLI for LLM model
  registration, benchmark evaluation and side-by-side divergence analysis, rule/prompt
  debugging, dual-agent simulation, and SOP/FAQ dialogue flywheel QA, remediation, and
  dataset export. Use when `evalctl` is available and the user requests benchmark
  evaluation or SOP-based multi-turn dialogue QA/data synthesis. Do NOT use when
  disabled in the workspace (e.g. `.eval_disabled` or missing `evalctl`), when the
  backend is unreachable without re-probing `evalctl system health` (or using
  `--in-process`), or for general code-sandbox, math-proof, or generic agent-tool
  benchmarks.
---

# Eval Platform 命令行技能 (`evalctl`)

通过统一命令行 `evalctl`（或源码目录下 `python -m cli` / `python backend/cli.py`）对接评测与数据飞轮平台。

## 1. 启动前探活与权限边界（先查后动）

```bash
evalctl system health                        # 退出码 0 表示本地 :9021 就绪；退出码 2 可改加全局 --in-process
evalctl --format compact system capabilities # 探测当前 Profile 放行的命令清单
```

- 已被策略禁用的命令不会出现在 `--help` 中；命中 `POLICY_DENIED`（退出码 `3`）时用 `evalctl system policy --check <cmd_id>` 排查。
- ⚠️ `eval-loop` Profile **不包含** `model.create` / `model.update` 与 `simulation` / `flywheel`；修改模型或跑飞轮需切回 `--profile full` 或 `safe`。

## 2. 全局参数硬约束与防爆上下文护栏

- **全局参数必须置于子命令之前**（放子命令后会报 Click 解析错误）：
  ```text
  evalctl [--out <path>] [--format table|compact|json] [--timeout 0] [--profile <name>] [--base-url <url>] [--in-process] [--yes] <group> <command> [子命令参数]
  ```
- **防爆上下文（必守）**：
  - 列表查询必加 `--brief`（并配全局 `--format table`）：`simulation recent --brief`、`benchmark tasks --brief`、`flywheel samples --brief`、`model list --brief`、`prompt list --summary`。
  - 大载荷输出必配全局 `--out <path>`：`simulation stream`（~219 KB+）、`benchmark side-by-side`（或 `--summary-only`）、`flywheel inspect-report`、`rule get`。
- **超时与串行并发**：
  - `simulation stream`、`flywheel judge/remediate` 或慢隧道请求加全局 `--timeout 0`；
  - `benchmark run --wait` / `flywheel batch --wait` 超过 30 题时调大 `--wait-timeout 3600`；单卡或带 `GPU_THREAD_LOCK` 的隧道服务必加 `--workers 1`。
- **评测 vs 规则质检分工边界**：
  - `benchmark run` 仅用于具备 `reference` / `rubric` / `regex_constraints` 的考题集（纯对话集会被默认拦截防假阳性 100% PASS；纯测速才传 `--allow-unlabeled`）。
  - `flywheel inspect-dataset` 专用于多轮业务/客服纯对话语料按 SOP + 红线 + FAQ 批量打分（只检不修）。

## 3. 按需参考文档路由

根据当前任务读取对应参考手册，避免无谓加载无关命令：

| 场景 | 参考文档 |
| :--- | :--- |
| 安装部署、启动 `:9021` 服务、跨项目路径语义、Profile 与退出码表 | [setup.md](./references/setup.md) |
| 接入远程推理隧道、常规评测对比与分歧诊断、规则/裁判 Prompt 调试、数据集筛选导出 | [workflows_benchmark.md](./references/workflows_benchmark.md) |
| 双 Agent 模拟对弈（含老师模型/思考模式造数）、飞轮质检/微创修复、批量治理与黄金集导出 | [workflows_flywheel.md](./references/workflows_flywheel.md) |
