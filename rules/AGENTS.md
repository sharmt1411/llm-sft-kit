# LLM SFT 工程规范（插件内置规则）

## 1. 配置归口与目录边界
- **插件只读与配置单一源**：本插件目录保持只读、无状态，禁止将任何具体项目变量回写进插件内的 `rules/AGENTS.md` 或全局 `mcp_config.json`；同时**禁止修改用户项目自带的根目录 `AGENTS.md`**。所有项目级非涉密配置统一维护在目标项目的 `configs/base.yaml`（`project.*` 与 `model.*`）。
- **标准目录与版本化**：实验配置采用 `configs/base.yaml` + 增量覆盖 `configs/exp_XXXX_<desc>.yaml`；`data/raw/` 只读，`data/processed/vN/` 与 `data/eval/vN/` 版本化且带 `manifest.json`；每次训练输出至独立目录 `runs/YYYY-MM-DD_<exp_name>/`；大文件与 `runs/*/checkpoints/` 不入 Git。

## 2. 训后记录规则
- 每次训练完成后，必须更新：
  1. 对应运行目录下的 `NOTES.md`（假设、结果、结论、问题/异常、下一步）；
  2. 项目根目录 `experiments.md`（一行一条实验记录）；
  3. 项目根目录 `lessons.md`（跨实验沉淀的规律或踩坑）。

## 3. 云端边界与安全约束
- **缓存隔离**：云端运行（Colab / Kaggle）严禁将模型/编译缓存写入 Google Drive 目录或工作配额盘，必须重定向至 `/tmp` 或 `/root/.cache`，过程 checkpoint 写入本地临时盘。具体同步与远程调度 SOP 见 `colab-ops` 技能。
- **密钥隔离**：`HF_TOKEN`、`WANDB_API_KEY`、`DASHSCOPE_API_KEY`、`NGROK_AUTHTOKEN` 等涉密凭据仅通过 Colab Secrets 或环境变量读取，严禁明文写入代码、配置文件、Git 或在日志/对话中输出。
- **操作授权**：发起远程 GPU 长耗时训练、切换运行时或挂载 Google Drive 前，须先经用户确认或由用户手动配合。

## 4. 评测平台门控
- 若 `SessionStart` 提示 `eval-platform` 被禁用（`.eval_disabled` 或未安装 `evalctl`），禁止调用 `eval-platform` 技能，也禁止自造简陋本地评测替代脚本（除非用户坚持，否则推荐接入评测后台）。
- 若仅提示后端（如 `:9021`）暂未就绪，不要主动调用 `eval-platform`；待用户启动服务或主动要求评测时，先执行 `evalctl system health` 重新探活（或按需使用 `--in-process`），健康后再调用。
