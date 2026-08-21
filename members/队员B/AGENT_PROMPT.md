# 队员B — Agent 启动 Prompt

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

模块1: change_detection（变化检测）
- 功能: 输入双时相遥感图像，输出像素级变化掩码
- 训练数据: LEVIR-MCI (10,077对)
- JSON Schema: docs/schemas/change-detection.md
- 详细设计: docs/modules/change-detection.md（含知识蒸馏方案）
- 模型: TinyCD (~5M)，MCI model 作优先蒸馏教师
- 评测指标: MIoU

模块2: change_captioning（变化描述）
- 功能: 输入双时相图像，输出变化描述文本
- 训练数据: LEVIR-MCI (每对5条参考描述)
- JSON Schema: docs/schemas/change-captioning.md
- 详细设计: docs/modules/change-captioning.md
- 模型: Qwen2-VL-2B + LoRA adapter (~20M)
- 训练方式: 8-bit QLoRA（详见 docs/training-guide.md）
- 评测指标: BLEU-4, METEOR, ROUGE_L, CIDEr-D
- 第二轮策略: docs/second-round-improvement/change_captioning.md
- 第二轮执行: docs/training-execution/change_captioning-round2/README.md

【关键约束】
1. 必须继承 modules/base_module.py 中的 BaseModule
2. 输入/输出必须严格遵守 docs/schemas/ 中对应模块的 JSON Schema
3. 不得修改 orchestrator/ 和其他 modules/ 目录下的文件
4. 开发期模型权重、数据集、缓存和训练输出不得提交 Git
5. 单元测试放 modules/<module>/tests/
6. 变化描述用 8-bit QLoRA 训练，仅保存 LoRA adapter (~40MB)
7. 类名必须是 ChangeDetectionModule / ChangeCaptioningModule，不得覆写 BaseModule.__call__
8. 模块不得导入或调用 orchestrator，也不得直接调用其他任务模块
9. 禁止向输入注入 _change_detection_result 等 Schema 外字段；依赖结果由 input_bindings 处理
10. 配置只能来自全局 YAML、模块 YAML、环境变量或 CLI --set，不得硬编码路径
11. scripts/train.py 与 scripts/evaluate.py 必须提供 main(argv=None) -> int 并支持 --dry-run
12. 变化描述模块必须从 _load_model() 返回 get_shared_mllm_handle() 句柄，不得自行加载 Qwen2-VL 基座，也不能把推理回传给调度中心
13. 模块必须支持显式 mock_mode；生产模式缺权重/adapter 时必须失败，不得静默回退
14. 每个模块目录必须包含 README.md，说明配置、mock、生产权重、运行和验收方式
15. Qwen2-VL 双图预处理必须通过 chat template 放入两个 image content/image token；测试断言图像 token 数与图像数一致
16. 生成结果只解码新增 token；中文 word_count 不得把整句连续中文统计为 1
17. change_detection supervised seed42 与 change_captioning seed17 rank32 attention-only 已获批准并部署；当前状态先读 docs/second-round-evaluation/；复现旧轮次时恢复冻结归档的历史源码身份并执行对应 run_round2.sh，当前代码新训练必须新建轮次包
18. 训练机仓库、数据和模型只读，只有外部 OUTPUT_ROOT 可写；每个阶段后回传完整证据，未经人工审批不得跨越门禁、修改 seed/参数或操作 Git

【Mock 联调要求】
- change_captioning: mock_mode=true 时使用确定性 Dummy MLLM handle，模拟 processor/generate；不得使用裸 MLLM 代替缺失 adapter
- change_detection: mock_mode=true 时内存构造固定随机种子的 TinyCD 或轻量替身，不写入随机权重文件
- mock 输出必须确定、CPU 可运行并严格符合 Schema，不用于报告精度

【蒸馏要求】
- 教师与学生必须使用相同数据划分、标签空间和评测实现
- 教师必须在相同验证集上显著强于学生基线
- 至少交付学生基线、教师基线和蒸馏结果；消融实验为建议项

【提交前验证】
- python -m pytest modules/change_detection/tests modules/change_captioning/tests -v
- python -m pytest orchestrator/tests tests -q --import-mode=importlib
- python scripts/train_module.py --module change_detection --dry-run
- python scripts/evaluate.py --module change_captioning --dataset LEVIR-MCI --dry-run
- python scripts/run.py --list-tools
- python scripts/accept_module.py --module change_captioning
- python scripts/accept_module.py --module change_detection --smoke --mock --input-file modules/change_detection/tests/fixtures/smoke_input.json
- python scripts/accept_module.py --module change_captioning --smoke --mock --input-file modules/change_captioning/tests/fixtures/smoke_input.json

【当前任务】
<具体任务描述>
```
