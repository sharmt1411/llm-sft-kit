---
name: colab-ops
description: >-
  Operates Google Colab remote GPUs through the `sft-colab` MCP server
  (`better_colab_MCP`): browser/runtime connection, accelerator switching,
  `rclone` + `MyDrive` on-demand sync, Colab Secrets subprocess propagation,
  foreground cell execution, 1/10-duration progress scheduling, and safe runtime
  shutdown. Use when `project.compute_target` in `configs/base.yaml` is `colab`
  and remote Colab execution or Drive sync is needed. Do NOT use for Kaggle
  notebooks or local GPU runs.
---

# Colab 远程 GPU 运维规范 (`sft-colab`)

> **Lazy MCP 提示**：插件安装后 `sft-colab` 可能以带插件前缀的 Lazy MCP 注册（如 `llm-sft-kit_sft-colab`），请先检查 `<mcp_servers>` 并通过 `call_mcp_tool` 访问。所有项目连接参数（`colab_notebook_url`、`rclone_remote`、`colab_dir`）统一读取自目标项目的 `configs/base.yaml`。

## 1. 连接顺序与依赖校验

1. **多项目冲突预检**：调用 `open_colab_browser_connection` 前，先检查 `http://127.0.0.1:9333/json/list` 是否有其他项目的活跃 Colab 页面；若存在冲突，按 [troubleshooting.md](./references/troubleshooting.md) 配置端口隔离。
2. **浏览器层 -> 算力层**：先调用 `open_colab_browser_connection`（传入 `configs/base.yaml` 中的 `project.colab_notebook_url`），**成功前禁止调用其他 `sft-colab` 工具**。切换 GPU 型号与挂载 Drive 均须由用户在 MCP 拉起的专用 Edge 窗口中手动完成，就绪后调用 `connect_runtime` 与 `check_gpu`。每次切换加速器或重建运行时都会断连，须重走完整连接与依赖校验。
3. **运行时依赖探活**（每次新建/切换实例必查）：
   ```bash
   python -c "import unsloth, trl, peft, bitsandbytes, datasets, accelerate, yaml, huggingface_hub, transformers; print('deps ok:', transformers.__version__, trl.__version__)"
   ```
   缺包或命中 Colab 新镜像版本冲突时，按 [troubleshooting.md](./references/troubleshooting.md) 锁定稳定版本安装后再次验真。

## 2. Google Drive 文件同步（`rclone` + `MyDrive`）与缓存隔离

- **路径约定**：`project.rclone_remote` 默认 `gdrive:ColabWork/<项目名>`，`project.colab_dir` 默认 `/content/drive/MyDrive/ColabWork/<项目名>`。
- **同步脚本**：由插件模板 [sync_drive_tpl.py](./scripts/sync_drive_tpl.py) 在项目初始化时复制到 `scripts/sync_drive.py`（底层调用 `rclone copy` 并读取 `configs/base.yaml`）：
  ```bash
  python scripts/sync_drive.py push                    # 训前或改代码/配置/数据后推送（可加 --dry-run）
  python scripts/sync_drive.py ls-runs                 # 离线查看云端实验目录
  python scripts/sync_drive.py pull --run <run_dir>    # 离线拉回轻量复盘产物（不含 checkpoints/权重）
  python scripts/sync_drive.py log <run_dir> --tail 50 # 离线直读云端 train.log
  python scripts/sync_drive.py push-notes <run_dir>    # 复盘更新 NOTES.md 后回推云端
  python scripts/sync_drive.py pull-best <run_dir>     # 仅最终交付需本地权重时定向拉取
  ```
- **缓存隔离与挂载**：`HF_HOME`、`TORCH_HOME`、`UNSLOTH_COMPILE_LOCATION`、`TRITON_CACHE_DIR` 必须重定向至 `/tmp` 或 `/root/.cache`，高频过程 checkpoint 写入 `/content/temp_training`。每次连接新实例均须重新授权挂载，建议将 `from google.colab import drive; drive.mount('/content/drive')` 放在 Notebook 首单元格。

## 3. Secrets 传递与前台执行规范

- **子进程隔离坑**：`google.colab.userdata.get(...)` 仅在 Notebook 内核进程可用，`!python scripts/train.py` 子进程无法直接访问。必须在启动单元格先将 Colab Secrets 注入 `os.environ`，子进程自动继承：
  ```python
  import os
  from google.colab import userdata

  for _k in ("HF_TOKEN", "WANDB_API_KEY", "WANDB_ENTITY", "DASHSCOPE_API_KEY", "NGROK_AUTHTOKEN"):
      if not os.environ.get(_k):
          try:
              _v = userdata.get(_k)
              if _v:
                  os.environ[_k] = str(_v).strip()
          except Exception:
              pass

  os.environ["COLAB_PROJECT_DIR"] = "<project.colab_dir>"
  %cd <project.colab_dir>
  !python scripts/train.py --exp_config configs/exp_0001_smoke_test.yaml --exp_name exp0001_smoke_test
  ```
- **前台运行与 `timeoutSeconds`**：长耗时训练或常驻推理必须通过 `add_code_cell`/`patch_cell` + `run_code_cell` 在前台单元格运行（`timeoutSeconds` 固定传 `30~60`，避免撞上 MCP 3 分钟 RPC 超时）；超时返回后单元格仍在云端执行，`run_shell_command` 仅用于短平快排查。
- **1/10 进度巡检与安全释放**：训练启动后估算总时长，用 `schedule` 按约 1/10 间隔定时调用 `read_cell_outputs` 读取最新约 20 行汇报进度；确认 `meta.json`、`NOTES.md`、`logs/train.log` 落盘且 Drive FUSE 刷盘后（`train.py --auto_disconnect` 已内置 `os.chdir("/content")` + `os.sync()` + `drive.flush_and_unmount()` 再 `runtime.unassign()`）释放实例。

遇到端口冲突、FUSE 缓存延迟、新镜像依赖冲突或关机卡死时，按需查阅 [troubleshooting.md](./references/troubleshooting.md)。
