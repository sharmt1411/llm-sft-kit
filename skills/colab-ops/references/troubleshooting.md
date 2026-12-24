# Colab 运维与同步排障手册

## 1. 多项目 Edge CDP 端口冲突检测与隔离

准备调用 `open_colab_browser_connection` 前，访问 `http://127.0.0.1:9333/json/list` 检查当前已打开的 `colab.research.google.com` 标签页：
- 若 `9333` 未开启或无其他项目的活跃 Colab 页面：直接使用默认配置。
- 若已有**其他项目的 Colab 页面**：直接连接会覆盖导航掉已有页面。
- 若已有另一个 `colab-mcp` 正连着**同一个** Notebook URL：后连会踢断先连（`Colab Frontend disconnected`）。

**确认存在冲突时的隔离方案**：
1. 探测一对空闲端口（如 WS 端口 `65037`、CDP 端口 `9334`），准备三个隔离环境变量（缺一不可）：
   - `COLAB_MCP_PORT`: `"65037"`（隔离本地 WebSocket 端口）
   - `COLAB_MCP_EDGE_CDP_PORT`: `"9334"`（隔离 Edge 调试端口）
   - `COLAB_MCP_EDGE_PROFILE`: `"<独立目录>"`（如 `~/.llm-sft-kit/edge-profiles/<project-name>`；必须更换 `--user-data-dir`，否则 Edge 会复用旧进程并忽略新 CDP 端口）
2. **按插件安装方式选择修改位置（保持全局插件只读）**：
   - **项目级挂载**（`.agents/plugins/llm-sft-kit/`）：可直接编辑当前项目下的 `.agents/plugins/llm-sft-kit/mcp_config.json`（`mcpServers.sft-colab.env`）。
   - **全局安装**（`~/.gemini/config/plugins/llm-sft-kit/`）：**不要原地修改全局插件的 `mcp_config.json`**（会覆盖所有其他项目）；应将冲突项目改为项目级插件挂载（`.agents/plugins/llm-sft-kit/`），再修改该副本下的 `mcp_config.json`。
3. 修改后提示用户重载/重启 `sft-colab` MCP 服务（新 Edge Profile 首次需登录 Google 账号）。

## 2. 运行时初始化与依赖版本冲突

- **`terminal endpoint is not available`**：刚切换加速器或刚完成 `connect_runtime` 时属 Colab 终端初始化短暂延迟，等待 3~5 秒重试（或先执行一次轻量代码单元格唤醒内核）。
- **Colab 新镜像版本冲突**：新版镜像（如 Python 3.13）可能预装 `transformers 5.x` 与 `trl 1.x`，直接装 `unsloth` 容易在分词器加载阶段报 `convert_to_native_format` `JSONDecodeError`。锁定稳定组合（且不覆盖 Colab 原生 `torch`/CUDA）：
  ```bash
  pip install -q --no-deps unsloth unsloth_zoo bitsandbytes peft accelerate datasets trl==0.24.0 transformers==4.57.3
  ```
  安装后再次执行 `import` 与版本号校验。

## 3. Google Drive 同步（`rclone` / FUSE）常见坑

- **Colab FUSE 缓存延迟**：Push 后通常无需重新挂载；若已挂载实例刚读过被修改的同名文件仍看到旧内容，先比对时间戳/校验和，确有延迟再执行 `drive.mount('/content/drive', force_remount=True)`。
- **`push` 不包含 `runs/`**：本地修改 `runs/<run_dir>/NOTES.md` 后必须使用 `python scripts/sync_drive.py push-notes <run_dir>` 回传，标准 `push` 会跳过 `runs/`。
- **网络代理与 403 限流**：`rclone` 授权与传输受本机 `HTTP_PROXY` / `HTTPS_PROXY` 影响；脚本默认 `--transfers 4 --fast-list` 降低 Google Drive API 限流风险。
- **超大文件跳过**：`pull` 默认 `--max-size 20M`，若单个 TensorBoard event 文件超过 20MB 会被跳过，按需追加 `--max-size` 调大。

## 4. 实例释放异常兜底

- **常驻服务占核导致 `shutdown_runtime` 超时**：若当前有常驻推理单元格（如 `deploy_serving.py` 的 Uvicorn 循环）占着 Jupyter 内核，直接调用 `shutdown_runtime` 会令注入的 `runtime.unassign()` 排队卡死。先通过 `run_shell_command` 停止前台进程（如 `pkill -f deploy_serving.py`）或中断内核，确认单元格已结束再调用 `shutdown_runtime`。
- **`RuntimeManagementError`**：免费 T4 等实例调用 `runtime.unassign()` 时偶发 `Unable to request VM unassignment`，提示用户在 Colab 页面右上角手动点击“断开连接并删除运行时”。
