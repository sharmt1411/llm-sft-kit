# Eval Platform 模拟对弈与数据飞轮工作流

> **双用途提示**：模拟对弈既可用于**压测微调模型实战能力**，也常用于**冷启动/长尾造数**——将高性能老师模型或开启思考参数（`thinking_enabled: true`）的模型挂为 `--target-model-id` 直接对弈采样，后台自动将每轮 `assistant` 的思考链 `thinking` 与正文剥离并一并入库，再经白盒质检与清洗导出高质量 SFT / CoT 蒸馏数据集。

## 1. 双 Agent 模拟对弈采样

```bash
# 0.（可选：老师模型/思考模式采样造数时）开启目标模型思考参数，模拟客户侧保持 NONE/LOW
evalctl model update <teacher_model_id> \
  --config-json '{"thinking_enabled": true, "thinking_level": "HIGH", "max_tokens": 4096}'

# 1. 流式运行对弈（进度打到 stderr；汇总 JSON 约 200KB+，务必加全局 --out 落盘）
#    全剧本批量采样传 --scenario-id all
evalctl --timeout 0 --out data/runs/sim_result.json simulation stream \
  --rule-id demo_after_sales \
  --target-model-id harmony-demo-target-model \
  --client-model-id vertex-gemini-flash-client \
  --judge-model-id vertex-gemini-flash-judge \
  --remediate-model-id vertex-gemini-flash-judge \
  --scenario-id case_01_standard_after_sales
```

## 2. 飞轮单条质检、微创修复与导出

```bash
# 查看飞轮样本摘要（--brief + --format table 防爆上下文）
evalctl --format table flywheel samples --rule-id demo_after_sales --brief --limit 20

# 按新规则重检（只检不修）或微创修复，再检查切题切片
evalctl --timeout 0 flywheel judge <sample_id> --rule-id demo_after_sales --judge-model-id vertex-gemini-flash-judge
evalctl --timeout 0 flywheel remediate <sample_id> --remediate-model-id vertex-gemini-flash-judge
evalctl flywheel slices-get <sample_id>

# 导出黄金 SFT 训练集（仅允许达标/人工放行样本，默认排除已导出评测集的同源对话并去重）
#   - 导出思考链做 CoT 蒸馏需显式加 --inject-thinking（replace 修复不重生成 thinking，强 CoT 建议筛 GOLD_PASS 用 export-selected）
#   - 去重参数：--enable-dedup/--no-dedup、--cluster-quota <K>（训练默认 20/评测默认 5）、--sim-threshold <θ>（默认 0.82）、--target-count <N>
#   - SFT 导出还支持：--mode create|append、--target-dataset-id <id>、--no-exclude-benchmark-exported
#   - 评测切题导出支持：--reserve-for-training（预留后续进训练集，主动标为普通题）
evalctl flywheel export-gold --rule-id demo_after_sales --version-tag v1.1 --cluster-quota 20 --sim-threshold 0.82
evalctl flywheel export-gold --rule-id demo_after_sales --version-tag v1.1_cot --inject-thinking
evalctl flywheel export-selected --sample-id <id1> --sample-id <id2> --inject-thinking
evalctl flywheel export-benchmark <sample_id> --dataset-id fw_eval_v1 --name "飞轮回归评测集" --cluster-quota 5
```

## 3. 批量飞轮治理与纯对话规则质检

```bash
# 批量飞轮治理（初检->AI修复->二检->gold/discarded；--input-file-path 为服务端路径）
evalctl --timeout 0 flywheel batch --rule-id demo_after_sales --input-file-path data/runs/raw.jsonl \
  --judge-model-id vertex-gemini-flash-judge --workers 1 --wait --wait-timeout 3600

# 纯对话数据集批量规则质检打分（只检不修，不触发 AI 修复；需入池复核可追加 --save-to-flywheel）
evalctl --timeout 0 flywheel inspect-dataset \
  --dataset-id <dataset_id> \
  --rule-id <rule_id> \
  --judge-model-id <judge_model_id> \
  --workers 4 --wait --brief

# 按任务 ID 查看未通过明细或落盘完整报告
evalctl flywheel inspect-report <task_id> --only-fail --brief
evalctl --out data/runs/inspect_report.json flywheel inspect-report <task_id>
```
