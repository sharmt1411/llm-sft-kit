---
name: sft-init
description: >-
  Initializes a new reproducible LLM LoRA/SFT project workspace: probes local
  tools (python, uv, git, rclone, evalctl), collects non-secret project settings,
  scaffolds configs/data/scripts/runs into the target repository (`configs/base.yaml`
  as the single project config source without modifying plugin files or user root
  `AGENTS.md`), guides Secrets and rclone/Drive setup, and verifies connectivity.
  Use ONLY during initial project or environment setup. Do NOT use for daily
  training runs or archival (use `sft-pipeline` instead).
---

# LLM SFT 项目与环境初始化

仅在**首次建项或环境初始化**时使用本技能；初始化完成后，日常数据准备、训练与归档请使用 `sft-pipeline`。

> [!IMPORTANT]
> **保持插件目录只读，且禁止创建或修改用户项目根目录的 `AGENTS.md`**。所有收集到的项目非涉密配置统一写入目标项目的 `configs/base.yaml`（`project.*` 与 `model.*`），以保证全局安装与多项目完全隔离。

## Step 1：环境预检（自动执行）

向用户提问前，先自动检查目标工作区与本机环境：
1. 检查目标目录是否已存在 `configs/`、`data/` 或 `scripts/`（未显式传入 `--force` 前禁止覆盖已有项目数据或配置）。
2. 探测本机工具：`python` / `python3`、`uv`（`sft-colab` MCP 所需）、`git`、`rclone`（执行 `rclone --version` 与 `rclone listremotes` 探测已配置的 Google Drive remote 如 `gdrive:`），以及 `evalctl` 与 `:9021` 后端状态（与 `SessionStart` 钩子输出对齐）。

## Step 2：收集缺失参数

检查目标项目 `configs/base.yaml`（若尚未生成则视为空），向用户收集缺失项：

| 参数 | 是否必填 | 落盘位置 (`configs/base.yaml`) | 说明 |
| :--- | :--- | :--- | :--- |
| 基座模型 | 必填 | `model.name_or_path` | 如 `Qwen/Qwen2.5-7B-Instruct` 或 4-bit 预量化仓库 |
| 思考模式 | 默认 `false` | `model.enable_thinking` | `false` 时剥离 `<think>...</think>` 做纯回复 Loss |
| 算力目标 | 必填 | `project.compute_target` | `colab` / `kaggle` / `local` |
| Colab Notebook URL | `colab` 时必填 | `project.colab_notebook_url` | 完整 URL（尚未创建时可在 Step 3 建好后回填） |
| `rclone` 远端路径 | `colab` 时必填 | `project.rclone_remote` | 默认按已探测 remote + 项目名自动推导为 `<remote>:ColabWork/<project_name>` |
| Colab Drive 挂载目录 | `colab` 时必填 | `project.colab_dir` | 默认自动推导为 `/content/drive/MyDrive/ColabWork/<project_name>`，需与 `rclone_remote` 对齐 |
| Hugging Face 仓库 | 可选 | `model.hf_repo_id` | 公开或私有 LoRA 目标仓库（如 `org/model-lora`） |
| `eval-platform` 状态 | 可选 | `project.eval_platform`（或 `.eval_disabled`） | 缺少后端时确认是后续启动还是通过 `--no-eval-platform` 禁用 |
| 数据源过采样权重 | 可选 | `data.source_weights` | 文件名子串 -> 过采样倍数（默认 `1`） |

## Step 3：生成项目脚手架并连接 Colab（若适用）

1. 使用本技能随附的脚手架脚本 [init_project.py](./scripts/init_project.py) 初始化目标工作区（执行时将脚本路径替换为本 `SKILL.md` 所在目录对应的绝对路径 `scripts/init_project.py`）：

```bash
python "<本技能绝对目录>/scripts/init_project.py" \
  --target-dir . \
  --model "<model.name_or_path>" \
  --compute-target "<colab|kaggle|local>" \
  --colab-notebook-url "<project.colab_notebook_url>" \
  --rclone-remote "<project.rclone_remote>" \
  --colab-drive-dir "<project.colab_dir>" \
  --hf-repo "<model.hf_repo_id>"
  # 按需追加：--enable-thinking | --eval-platform "<enabled|disabled|pending>" | --no-eval-platform
```

2. 校验目标项目已生成 `configs/base.yaml`、`configs/exp_0001_smoke_test.yaml`、`scripts/{prepare_data,train,deploy_serving,sync_drive}.py`、`experiments.md`、`lessons.md` 与 `.gitignore`。
3. 当 `project.compute_target == "colab"` 时：先加载 `colab-ops` 技能完成 Edge CDP 多项目冲突预检，再通过 `<mcp_servers>` 查找带插件前缀的 `sft-colab` Lazy MCP 服务并调用 `open_colab_browser_connection`。若用户尚未创建 Notebook，传入默认 URL 拉起专用 Edge 窗口，请用户在其中登录账号并新建 Notebook 后将 URL 回填到目标项目的 `configs/base.yaml`（切勿在普通浏览器中创建，以免专用 Edge Profile 仍需重新登录）。

## Step 4：引导用户完成人工安全与授权配置

请用户完成以下手动步骤后回复确认（严禁在对话或代码中粘贴明文密钥）：
1. **凭据配置**：
   - **Colab**：在左侧栏 **Secrets（钥匙图标）** 中添加所需密钥并开启当前 Notebook 访问开关（每个新建 Notebook 需开启一次）：`HF_TOKEN`（受限基座或推送 LoRA 必填）、`WANDB_API_KEY` / `WANDB_ENTITY`（可选）、`NGROK_AUTHTOKEN`（可选，未配自动回退 `cloudflared`）、`DASHSCOPE_API_KEY`（可选）。
   - **Local / Kaggle**：通过系统环境变量或 Kaggle Add-ons -> Secrets 配置（Kaggle 不支持 `sft-colab` MCP）。
2. **`rclone` 与 Colab 运行时（仅 `colab` 场景）**：
   - 若 Step 1 未检测到可用 Google Drive remote，请用户安装 `rclone` 并执行 `rclone config` 完成 Google Drive 授权（默认名 `gdrive`；代理网络下确认 `HTTP_PROXY`/`HTTPS_PROXY` 可用）。
   - 在 MCP 拉起的 Edge 窗口中选择目标 GPU 运行时（训练推荐 A100，冒烟/推理可用 L4/T4）；先等 Step 5 完成首次 `push` 后再执行 `drive.mount`。
3. **可选 `eval-platform` 后端**：若启用评测平台，确认 `evalctl` 已安装且 `:9021` 后端运行（或走 `--in-process`）。

## Step 5：连通性与就绪验收

用户确认 Step 4 就绪后依次验真：
- **若为 `colab`**：
  1. 本机执行 `python scripts/sync_drive.py check` 与 `python scripts/sync_drive.py push` 推送初始骨架（先推后挂避免首次挂载 FUSE 缓存延迟）。
  2. 请用户在 Colab 运行 `from google.colab import drive; drive.mount('/content/drive')`，调用 `connect_runtime` 后验证 `<project.colab_dir>/configs/base.yaml` 存在且可读（若此前已挂载遇缓存延迟，改用 `force_remount=True`）。
  3. 按 `colab-ops` 在运行时中探活 `unsloth`、`trl`、`peft`、`bitsandbytes`、`datasets`、`accelerate`、`yaml`、`huggingface_hub`，缺包时通过单元格安装并复验。
- **若启用 `eval-platform`**：执行 `evalctl system health`（或 `evalctl --format compact system capabilities`）确认就绪。
- 验收通过后交接给 `sft-pipeline`：放入原始 `.jsonl` 到 `data/raw/` -> 运行 `prepare_data.py --version v1` -> `sync_drive.py push` -> 执行 2-step 冒烟测试（`exp_0001_smoke_test.yaml`）。
