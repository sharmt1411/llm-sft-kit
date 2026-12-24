# Eval Platform 部署、路径语义与退出码参考

## 1. 下载与安装（当前环境尚未部署时）

- 源仓库：`https://github.com/sharmt1411/eval-platform.git`（要求 Python >= 3.10；若启动前端 Web 工作台另需 Node.js >= 18）。
  ```bash
  git clone https://github.com/sharmt1411/eval-platform.git
  cd eval-platform
  pip install -r backend/requirements.txt
  pip install -e .
  ```
- 仅安装 CLI 客户端连接远端 HTTP 服务：
  ```bash
  pip install "git+https://github.com/sharmt1411/eval-platform.git"
  ```
- 若使用 Google Vertex AI 模型，需先在本机完成 ADC 鉴权（`gcloud auth application-default login`），并在环境变量或模型配置中指定 Project ID 与 Location。

## 2. 启动本地服务与传输模式

> 长期运行服务需由用户手动运行或获批后启动。

```bash
# 1. 启动后端 FastAPI 服务（默认监听 127.0.0.1:9021，API 文档 http://127.0.0.1:9021/docs）
uvicorn backend.app.main:app --host 127.0.0.1 --port 9021 --reload

# 2. 可选：启动前端 Web 工作台（默认监听 http://localhost:5173，反向代理 /api 至 9021）
cd frontend && npm install && npm run dev
```

- 默认连接 `http://127.0.0.1:9021`，可通过全局 `--base-url` 或环境变量 `EVALCTL_BASE_URL` 指向其他地址。
- 纯 CLI 调测且未启动 `:9021` 服务时，可加全局 `--in-process` 通过 ASGI 进程内直调；已有服务运行时优先走 HTTP 模式，以免 SQLite 并发写冲突。

## 3. 跨项目调用的路径语义

在外部训练/微调仓库中调用 `evalctl` 时，严格区分两类路径：
- **客户端当前路径**（相对当前终端工作目录）：`dataset import --file`、`--payload`、`--out`、`--save-jsonl`、`--dialogue-file`、`--messages-file`、`--template-file`、`--assembled-prompt-file`。
- **平台服务端路径**（相对平台仓库根目录或服务端绝对路径）：`benchmark run --dataset-path`、`flywheel batch --input-file-path`、`flywheel inspect-dataset --dataset-path`、`dataset import --source-file-path`。
- **外部项目标准导入做法**：先用 `evalctl dataset import --dataset-id <id> --dataset-type benchmark --file <本地路径>` 导入，平台自动落盘为 `data/datasets/<id>.jsonl` 并返回 `file_path`，随后使用该平台路径运行 `benchmark run --dataset-path ...`。

## 4. Permission Profile 与协议约定

- 内置 5 套 Profile：`full`（默认全开，60 条）、`safe`（禁用删除与重置）、`readonly`（仅只读查询与组装预览）、`eval-loop`（评测调优闭环，仅放行 31 条命令，**不含** `model.create`/`model.update` 与 `simulation`/`flywheel`）、`flywheel-loop`（对弈修复闭环）。
- 通过全局 `--profile <name>` 切换；破坏性操作二次确认补加全局 `--yes`。
- **输出流分离**：成功时 `stdout` 仅输出合法 JSON（或 `--format table`）；轮询进度、SSE 逐轮日志与错误 JSON 均输出到 `stderr`。
- **复杂载荷传递**：写/运行类命令支持 `--payload <file.json|->`（`-` 从 stdin 读取）与 `--payload-json '<json>'`，再叠加具体 CLI 选项覆盖。

## 5. 退出码速查

| 退出码 | 含义 | 常见处理建议 |
| :---: | :--- | :--- |
| `0` | 成功 | 解析 stdout JSON 结果 |
| `1` | 参数错误或后端 HTTP 4xx/5xx 业务异常 | 查看 stderr JSON `error.message`（如全局参数放错位置、缺必填项） |
| `2` | 后端连接失败或请求超时 | 检查 `:9021` 服务是否启动；长耗时请求加全局 `--timeout 0` 或调大 `--wait-timeout` |
| `3` | 命令被当前权限策略拦截 (`POLICY_DENIED`) | 运行 `evalctl system policy --check <cmd_id>`；如修改模型配置需切回 `full` 或 `safe` |
| `4` | 破坏性命令缺少确认 (`CONFIRMATION_REQUIRED`) | 确认无误后在全局参数补加 `--yes` |
