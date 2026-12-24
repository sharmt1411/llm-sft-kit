# Eval Platform 评测、调试与数据集工作流

## 闭环 0：动态接入远程推理地址（Colab / Kaggle / 隧道评测）

```bash
# 1. 更新已有模型或注册新模型
#    注意：openai / harmony 协议的 --api-url 必须填完整端点（含 /v1/chat/completions）
evalctl model update <model_id> --api-url https://<tunnel-host>/v1/chat/completions
# 或注册新模型：
evalctl model create --id qwen3-sft --name "Qwen3-SFT" --provider-type openai \
  --api-url https://<tunnel-host>/v1/chat/completions --model-name qwen3-8b

# 2. 连通性探测 + 单轮对话验真
evalctl model test <model_id>
evalctl model chat <model_id> --message "你好，请简要自我介绍"
```

## 闭环 1：外部导入 -> 常规评测对比 -> 分歧诊断

```bash
# 1. 紧凑查看模型，导入外部评测集并核对资产列表
evalctl --format table model list --brief
evalctl dataset import --dataset-id my_eval --dataset-type benchmark --file ./eval.jsonl
evalctl --format table dataset list

# 2. 发起多模型横向对比评测并等待完成
#    注：仅针对具备 reference/rubric/regex_constraints 的考题集
#    注：单卡/内网穿透串行服务务必设 --workers 1、调大 --wait-timeout 并加全局 --timeout 0
evalctl --timeout 0 benchmark run \
  --dataset-path data/datasets/my_eval.jsonl \
  --model-id qwen3-sft --model-id mock-a \
  --judge-model-id vertex-gemini-flash-judge \
  --workers 1 --wait --wait-timeout 3600

# 3. 先看分歧摘要，再把明细落盘做深度分析
evalctl benchmark side-by-side <task_id> --filter divergence --summary-only
evalctl --out data/runs/debug_sbs.json benchmark side-by-side <task_id> --filter fail
```

## 闭环 2：规则 / 提示词模板调优与在线实测

```bash
# 1. 紧凑列出提示词摘要或规则列表
evalctl --format table prompt list --summary
evalctl --format table rule list

# 2. 基于真实规则动态拼装调试 Prompt 并落盘，再直接用该报文实测
evalctl --out data/runs/debug_req.json rule debug-prompt --rule-id demo_after_sales --prompt-type judge
evalctl rule test-prompt --model-id vertex-gemini-flash-judge --payload data/runs/debug_req.json

# 3. 常规评测裁判 Prompt 调试同理
evalctl --out data/runs/bench_judge.json benchmark debug-judge --dataset-path data/datasets/demo_benchmark.jsonl
evalctl benchmark test-judge --model-id vertex-gemini-flash-judge --payload data/runs/bench_judge.json
```

## 闭环 3：数据集智能抽样试算与条件过滤导出

```bash
# 1. 查看历史基准模型线与分类分布
evalctl dataset filter-options demo_benchmark

# 2. 试算并另存为聚焦薄弱错题的新评测集（append 模式自动开启四步去重，可选 --enable-dedup/--cluster-quota/--sim-threshold/--target-count）
evalctl dataset export-preview demo_benchmark --export-scope failed_only --model-line gpt-oss-20b
evalctl dataset export demo_benchmark \
  --export-scope failed_only --model-line gpt-oss-20b \
  --export-target save_dataset --target-dataset-id demo_failed_focus

# 3. 外部数据集追加导入（append 模式默认去重，同步维护 .dedup_cache.json；--no-dedup 可显式关闭）
evalctl dataset import --dataset-id ext_eval --dataset-type benchmark --mode append --file raw_eval.jsonl --cluster-quota 5
```
