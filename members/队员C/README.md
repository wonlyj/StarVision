# 队员C — 图像描述 + 视觉问答

## 负责模块

| 模块 | 类型 | 训练方式 | 预估时间 |
|------|------|---------|---------|
| image_captioning | MLLM LoRA | 8-bit QLoRA | ~4h GPU |
| visual_qa | MLLM LoRA | clean_weak_rebalance_v1 seed42 | 第二轮已部署并通过默认路径验收 |

## 开发前必读

1. `CLAUDE.md` — 项目治理规则
2. `README.md` — 统一运行、训练与评测入口
3. `orchestrator/src/execution.py` — `task_id`、依赖和 `input_bindings` 契约
4. `configs/loader.py` — 配置合并和命令行覆盖规则
5. `docs/interface-spec.md` — BaseModule 接口规范
6. `docs/coding-standards.md` — 编码 + 测试 + Git 规范
7. `docs/training-guide.md` — QLoRA 训练指南
8. `docs/git-management.md` — 分支和 PR 规则

开始开发前，在自己的功能分支执行：

```bash
git fetch origin
git rebase origin/main
```

## 模块文档

- 图像描述 Schema: `docs/schemas/image-captioning.md`
- 图像描述设计: `docs/modules/image-captioning.md`
- VQA Schema: `docs/schemas/visual-qa.md`
- VQA 设计: `docs/modules/visual-qa.md`（含10类问题详解）
- VQA 第二轮策略: `docs/second-round-improvement/visual_qa.md`
- VQA 第二轮冻结归档: `docs/training-execution/visual_qa-round2/README.md`

复现第二轮时先恢复归档记录的历史源码身份；基于当前代码的新训练必须建立新轮次包，不能刷新
第二轮 manifest 或 SHA256。

## 工作目录

```
modules/image_captioning/    ← 独占
modules/visual_qa/           ← 独占
```

## 训练数据

| 数据集 | 用途 | 规模 |
|--------|------|------|
| VRSBench Caption | 图像描述训练 | ~30K 条描述 |
| VRSBench VQA | VQA 主训练集 | 123,221 QA |
| MME-RealWorld RS | VQA 辅助训练集 | 3,738 QA |

## 数据增强

VRSBench 人工标注是监督金标准。GeoPix 或其他教师生成内容只能作为软标签或额外样本，必须保留教师名称、版本、Prompt、置信度和过滤规则，且不得覆盖人工标签。

图像描述评测中 CHAIR 是幻觉率，**越低越好**。VQA 必须报告整体准确率、十类分项准确率和拒答表现。

## 集成契约

- 类名必须分别为 `ImageCaptioningModule` 和 `VisualQAModule`。
- 不得覆写 `BaseModule.__call__`。
- 不得向输入中注入任何 Schema 外的 `_xxx_result` 字段；跨任务依赖由调度中心 `input_bindings` 处理。
- 模块不得导入或调用 `orchestrator`，也不得直接调用其他任务模块。
- 配置仅来自全局 YAML、模块 YAML 和 CLI `--set`；不得硬编码本机路径。
- `scripts/train.py` 与 `scripts/evaluate.py` 必须暴露 `main(argv=None) -> int`，并支持 `--dry-run`。
- 两个模块的 `_load_model()` 必须返回 `get_shared_mllm_handle()` 句柄，不得各自加载 Qwen2-VL 基座。
- 开发期权重、数据集、缓存和训练输出不得提交 Git。

## PR 前验证

```bash
python -m pytest modules/image_captioning/tests modules/visual_qa/tests -v
python -m pytest orchestrator/tests tests -q --import-mode=importlib
python scripts/train_module.py --module image_captioning --dry-run
python scripts/evaluate.py --module visual_qa --dataset VRSBench --dry-run
python scripts/run.py --list-tools
python scripts/accept_module.py --module image_captioning
python scripts/accept_module.py --module visual_qa
```

## 第二轮结果、复现与新训练

`visual_qa` 已选择 clean_weak_rebalance_v1 seed42，完成默认路径替换和真实验收；当前证据见
`docs/second-round-evaluation/visual_qa/`。`image_captioning` 未参加本次五模块第二轮，
继续使用第一轮 adapter。

如需复现第二轮，策略文档回答“为什么这样训练”，冻结归档回答“当时如何执行”；必须先恢复
历史源码身份。基于当前代码的新训练应建立新轮次包。

4090 训练机 agent 必须只读挂载仓库、数据和基座模型，只向外部 `OUTPUT_ROOT` 写入；仅通过
归档的 `run_round2.sh` 执行，先运行 preflight。两个 screen 结束后必须停止，等待人工
`final_selection.json`；不得修改 Git、代码、数据、参数或 seed。

### 开发期兼容性检查

两个 LoRA 模块在 `mock_mode=true` 时使用确定性的 Dummy MLLM handle，模拟 processor 与
`generate()`，分别返回符合 Schema 的固定描述或答案。不得因 adapter 不存在而静默
使用裸 MLLM；生产模式缺 adapter 必须失败。

```bash
python scripts/accept_module.py --module image_captioning \
  --smoke --mock \
  --input '{"image":"modules/image_captioning/tests/fixtures/scene.png"}'

python scripts/accept_module.py --module visual_qa \
  --smoke --mock \
  --input '{"image":"modules/visual_qa/tests/fixtures/scene.png","question":"图中有什么？"}'
```

## 启动 Agent

将 `members/队员C/AGENT_PROMPT.md` 的内容粘贴给 Claude Code。
