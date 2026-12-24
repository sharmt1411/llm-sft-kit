---
name: sft-pipeline
description: >-
  Runs daily LLM 4-bit LoRA/SFT iterations on an initialized project: prepares
  versioned ChatML datasets with stratified anti-leakage splitting and source
  weights, launches pure-assistant-reply-loss training, validates outputs, and
  archives run records (`NOTES.md`, `experiments.md`, `lessons.md`). Use after
  workspace initialization for data preparation, experiments, and post-run
  archival. Do NOT use for initial project scaffolding (use `sft-init`) or
  model serving deployment (use `sft-serving`).
---

# LLM SFT 训练与归档闭环

> 前置条件：若工作区尚未初始化（缺少 `configs/base.yaml`、`scripts/prepare_data.py`、`scripts/train.py`），请先使用 **`sft-init`**。本技能随附的脚本模板 [prepare_data_tpl.py](./scripts/prepare_data_tpl.py) 与 [train_sft_tpl.py](./scripts/train_sft_tpl.py) 会在初始化时分别复制为项目内的 `scripts/prepare_data.py` 与 `scripts/train.py`。

## 1. 准备版本化数据集并验真

将标准 ChatML 格式原始 `.jsonl`（每行 `{"messages": [...]}`）放入 `data/raw/`，按需在 `configs/base.yaml` 的 `data.source_weights` 配置按文件名子串匹配的过采样权重后运行：

```bash
python scripts/prepare_data.py --version v1 --config configs/base.yaml
```

脚本内置保障：按 `model.enable_thinking` 控制是否剥离 `<think>...</think>`、按数据源确定性分层切分防泄漏、`source_weights` 仅作用于 `train.jsonl`（验证集保持 1x 分布）、默认拒绝覆盖既有版本（需显式 `--overwrite`）、落盘含 SHA256 与统计的 `manifest.json`。

**成功验真**：检查 `data/processed/vN/manifest.json` 存在，且 `summary.total_train_samples > 0`、`summary.total_val_samples > 0`。

## 2. 配置增量实验、同步与启动训练

保持 `configs/base.yaml` 稳定，仅在 `configs/exp_XXXX_<desc>.yaml` 中写入覆盖字段。调整 GPU 规格、`eval_steps` 或 `max_seq_length` 前先查阅 [hardware_pitfalls.md](./references/hardware_pitfalls.md)。

当 `configs/base.yaml` 中 `project.compute_target == "colab"` 时，每次更新清洗数据、实验配置或脚本后，先本机推送再触发 Colab 单元格运行（具体远程启动与 1/10 巡检见 `colab-ops`）：

```bash
python scripts/sync_drive.py push
```

启动命令（本地或 Colab 单元格）：

```bash
# 2-step 全链路冒烟验证
python scripts/train.py --exp_config configs/exp_0001_smoke_test.yaml --exp_name exp0001_smoke_test

# 正式实验
python scripts/train.py --exp_config configs/exp_0002_baseline.yaml --exp_name exp0002_baseline
```

**成功验真**：确认目标运行目录 `runs/YYYY-MM-DD_<exp_name>/eval_results.json` 已生成，且其中的 `eval_loss` 为合法有限数值（非 `null`/`NaN`）。

## 3. 强制训后归档与复盘

当 `project.compute_target == "colab"` 时，先从 Drive 拉回轻量复盘产物（自动跳过权重文件，即使 Colab 实例已关闭也可执行）：

```bash
python scripts/sync_drive.py ls-runs              # 可选：查看云端 run_dir 名称
python scripts/sync_drive.py pull --run <run_dir>
```

确认运行目录包含 `config.yaml`、`meta.json`、`logs/train.log`、`eval_results.json` 与 `NOTES.md`（`checkpoints/{best,last}` 保留在云端 Drive 或本地盘），随后依次更新（格式见 [notes_and_schema.md](./references/notes_and_schema.md)）：
1. `runs/.../NOTES.md`（结论、问题/异常、下一步）
2. `experiments.md`（一行一条实验汇总）
3. `lessons.md`（跨实验规律与踩坑）

Colab 场景下，更新完笔记后用 `push-notes` 回传云端（`push` 默认跳过 `runs/`）；仅当最终交付确需本地权重时再定向拉取 `checkpoints/best`：

```bash
python scripts/sync_drive.py push-notes <run_dir>
# 仅交付需要本地权重时：python scripts/sync_drive.py pull-best <run_dir> --dest ./final_adapter
```
