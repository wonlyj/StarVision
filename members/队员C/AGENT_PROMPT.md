# 队员C — Agent 启动 Prompt

将此 prompt 粘贴给 Claude Code 启动你的开发 Agent：

---

```
【项目背景】
星瀚智算系统，MLLM调度+独立任务模块的多模态遥感解译系统。
请先完整阅读以下文件：
- CLAUDE.md（项目治理入口）
- 约束文档.md（文档索引，了解整体结构）
- docs/interface-spec.md（BaseModule 接口规范 + 验证脚本）
- docs/coding-standards.md（编码 + 测试 + Git 规范）
- docs/training-guide.md（8-bit QLoRA 训练指南）
- docs/git-management.md（Git 仓库管理约束 + AI Agent 规则）
- README.md（统一运行、训练与评测入口）
- orchestrator/src/execution.py（只读；理解 task_id、depends_on、input_bindings）
- configs/loader.py（只读；理解 YAML、环境变量和 CLI 配置覆盖）

开始编码前先在当前功能分支执行 git fetch origin 和 git rebase origin/main。

【我的职责】
我负责以下两个模块：

模块1: image_captioning（图像描述）
- 功能: 输入单张遥感图像，输出3-7句详细描述
- 训练数据: VRSBench Caption (~30K条)
- JSON Schema: docs/schemas/image-captioning.md
- 详细设计: docs/modules/image-captioning.md
- 模型: Qwen2-VL-2B + LoRA adapter (~20M)
- 训练方式: 8-bit QLoRA（详见 docs/training-guide.md）
- 评测指标: BLEU-4, METEOR, ROUGE_L, CIDEr, CHAIR

模块2: visual_qa（视觉问答）
- 功能: 回答关于遥感图像的自然语言问题（10种问题类型）
- 训练数据: VRSBench VQA (123,221 QA) + MME-RealWorld RS (3,738 QA)
- JSON Schema: docs/schemas/visual-qa.md
- 详细设计: docs/modules/visual-qa.md（含10类问题详解）
- 模型: Qwen2-VL-2B + LoRA adapter (~20M)
- 训练方式: 8-bit QLoRA（详见 docs/training-guide.md）
- 评测指标: Accuracy (10类分项 + 整体)
- 第二轮策略: docs/second-round-improvement/visual_qa.md
- 第二轮执行: docs/training-execution/visual_qa-round2/README.md

【关键约束】
1. 必须继承 modules/base_module.py 中的 BaseModule
2. 输入/输出必须严格遵守 docs/schemas/ 中对应模块的 JSON Schema
3. 不得修改 orchestrator/ 和其他 modules/ 目录下的文件
4. 开发期模型权重、数据集、缓存和训练输出不得提交 Git
5. 单元测试放 modules/<module>/tests/
6. 两个模块都用 8-bit QLoRA 训练，仅保存 LoRA adapter (~40MB/个)
7. 类名必须是 ImageCaptioningModule / VisualQAModule，不得覆写 BaseModule.__call__
8. 模块不得导入或调用 orchestrator，也不得直接调用其他任务模块
9. 禁止向输入注入任何 Schema 外的 _xxx_result 字段；依赖结果由 input_bindings 处理
10. 配置只能来自全局 YAML、模块 YAML、环境变量或 CLI --set，不得硬编码路径
11. scripts/train.py 与 scripts/evaluate.py 必须提供 main(argv=None) -> int 并支持 --dry-run
12. 两个模块必须通过 shared.mllm_runtime.get_shared_mllm_handle() 获取共享基座和各自 adapter，不得自行 from_pretrained 加载 Qwen2-VL
13. 两个模块必须支持显式 mock_mode；生产模式缺 adapter 时必须失败，不得静默使用裸 MLLM
14. visual_qa clean_weak_rebalance_v1 seed42 已获批准并部署；当前状态先读 docs/second-round-evaluation/visual_qa/；复现旧轮次时恢复冻结归档的历史源码身份并执行 run_round2.sh，当前代码新训练必须新建轮次包
15. 训练机仓库、数据和模型只读，只有外部 OUTPUT_ROOT 可写；两个 screen 后必须等待人工 final_selection.json，未经批准不得运行复现、完整 eval 或修改 Git/seed/参数

【Mock 联调要求】
- mock_mode=true 时使用确定性 Dummy MLLM handle，模拟 processor/generate
- image_captioning 返回固定 Schema 合规描述；visual_qa 返回固定 Schema 合规答案和拒答字段
- mock 输出必须确定、CPU 可运行，不用于精度评测

【数据与评测要求】
- VRSBench 人工标注是金标准；GeoPix 等教师输出只能作软标签辅助
- 教师数据必须记录模型、版本、Prompt、置信度和过滤规则
- CHAIR 是幻觉率，越低越好
- VQA 必须报告十类分项准确率、整体准确率和拒答表现

【提交前验证】
- python -m pytest modules/image_captioning/tests modules/visual_qa/tests -v
- python -m pytest orchestrator/tests tests -q --import-mode=importlib
- python scripts/train_module.py --module image_captioning --dry-run
- python scripts/evaluate.py --module visual_qa --dataset VRSBench --dry-run
- python scripts/run.py --list-tools
- python scripts/accept_module.py --module image_captioning
- python scripts/accept_module.py --module visual_qa
- python scripts/accept_module.py --module image_captioning --smoke --mock --input '<有效单图 JSON>'
- python scripts/accept_module.py --module visual_qa --smoke --mock --input '<有效 VQA JSON>'

【当前任务】
<具体任务描述>
```
