---
name: sft-serving
description: >-
  Deploys a fine-tuned 4-bit base + LoRA adapter as an OpenAI-compatible SSE
  streaming endpoint (`/v1/chat/completions`) on single or multi-GPU hosts
  (such as Colab L4/T4 or Kaggle T4x2), measures TTFT/TPOT/TPS, validates
  single-instance base-vs-LoRA A/B toggling via `disable_adapter`, and exposes
  a public tunnel for `evalctl`. Use when a trained LoRA adapter checkpoint or
  HF repo is ready for live inference or evaluation. Do NOT use before training
  an adapter (use `sft-pipeline`) or for batch offline scoring without an HTTP
  endpoint.
---

# SFT 模型推理服务部署与隧道暴露

本技能随附的模板脚本 [deploy_t4x2_tpl.py](./scripts/deploy_t4x2_tpl.py) 会在项目初始化（`sft-init`）时复制到项目内的 `scripts/deploy_serving.py`，用于将训练好的 LoRA adapter 部署为 OpenAI 兼容 SSE 端点。

## 1. 脚本内置核心特性

- **缓存隔离**：强制将 `HF_HOME=/tmp/hf_cache` 与 `TORCH_HOME=/tmp/torch_cache`，保护云端配额盘与 Drive 目录。
- **多卡均衡分配**：通过 `device_map="auto"` + `--max-gpu-gib`（默认 `14.2`，适配 16GB T4）避免 4-bit 大模型溢出到 CPU。
- **精度与预热**：不支持原生 BF16 的 GPU（如 Turing `sm_75`）自动切 `float16`；启动后执行 3-token 静默预热清除一次性 C++/内核警告。
- **SSE 流式与单实例 A/B 对比**：`/v1/chat/completions` 支持 `stream=True`（避开免费 Cloudflare 隧道 ~100s 非流式网关超时）；请求中传入 `disable_adapter: true`（或 `model: "base"`）即可动态切换 `MODEL.disable_adapter()`，零额外显存做基座/微调对比。
- **独立隧道进程**：自动优先使用 `NGROK_AUTHTOKEN`，未配则以 `start_new_session=True` 拉起 `cloudflared`（避免单元格中断误杀隧道）。

## 2. 启动推理服务（跨平台 CLI）

使用标准 CLI 参数启动（兼容 Windows PowerShell、macOS、Linux 与 Colab/Kaggle 单元格）：

```bash
python scripts/deploy_serving.py \
  --base-model "<base_model_id_or_path>" \
  --lora-repo "<lora_repo_id_or_local_checkpoint_dir>" \
  --max-gpu-gib 14.2 \
  --port 8000
```

常用可选参数：`--enable-thinking`（开启思考模式，默认关闭）、`--no-tunnel`（仅本地 `127.0.0.1` 监听，不拉起公网隧道）。也可通过环境变量 `BASE_MODEL_ID`、`LORA_REPO_ID`、`MAX_GPU_MEMORY_GIB`、`PORT`、`NGROK_AUTHTOKEN` 提供默认值。

## 3. 启动后验真（必做）

端点打印 `Local endpoint` / `Public endpoint` 后，执行两步验真确认服务健康且 A/B 切换生效（以下 `curl` 示例适用于 bash / Colab / Kaggle；Windows PowerShell 请改用 `curl.exe` 或 `Invoke-RestMethod`）：

```bash
# 1. 健康探活（预期 HTTP 200，返回 "status": "ok" 与 "supports_disable_adapter": true）
curl -fsS http://127.0.0.1:8000/health

# 2. 单实例 LoRA vs Base A/B 切换验真（返回 metrics 中应分别体现 "adapter_disabled": false 与 true）
curl -fsS -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"sft","messages":[{"role":"user","content":"你好"}],"max_tokens":32,"disable_adapter":false}'

curl -fsS -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"base","messages":[{"role":"user","content":"你好"}],"max_tokens":32,"disable_adapter":true}'
```

## 4. 对接外置 `eval-platform`（若已启用）

验真通过并拿到公网地址 `https://<tunnel-host>` 后，对接 `evalctl`（单卡串行服务评测时配合 `--workers 1`；若不确定 `<model_id>`，先向用户确认）：

```bash
evalctl model update <model_id> --api-url https://<tunnel-host>/v1/chat/completions
evalctl model test <model_id>
```
