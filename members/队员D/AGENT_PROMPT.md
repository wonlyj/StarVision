# 队员D — Agent 启动 Prompt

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
- docs/training-guide.md（训练环境与统一入口）
- docs/git-management.md（Git 仓库管理约束 + AI Agent 规则）
- README.md（统一运行、训练与评测入口）
- orchestrator/src/execution.py（只读；理解 task_id、depends_on、input_bindings）
- configs/loader.py（只读；理解 YAML、环境变量和 CLI 配置覆盖）

开始编码前先在当前功能分支执行 git fetch origin 和 git rebase origin/main。

【我的职责】
我负责以下两个模块：

模块1: visual_grounding（视觉定位）
- 功能: 根据自然语言指代描述，在遥感图像中定位目标
- 训练数据: VRSBench Referring (52,472条)
- JSON Schema: docs/schemas/visual-grounding.md
- 详细设计: docs/modules/visual-grounding.md（含GeoPix跨任务迁移方案）
- 模型: MLLM视觉特征 + Grounding Head (~20M)
- 训练方式: FP16 直接训练（仅20M，无需量化）
- 评测指标: Acc@0.5, Acc@0.7

模块2: object_counting（目标计数）
- 功能: 统计遥感图像中特定类型目标的数量
- 训练数据: VRSBench + MME-RealWorld RS；XLRS-Bench 仅作最终评测
- JSON Schema: docs/schemas/object-counting.md
- 详细设计: docs/modules/object-counting.md（含检测教师蒸馏方案）
- 模型: YOLO-Nano (~5M)
- 训练方式: FP16 直接训练（仅5M，无需量化）
- 评测指标: Accuracy, MAE, RMSE

【关键约束】
0. visual_grounding seed3407 best-mean-IoU 和 object_counting distill seed17 已获批准并部署，
   seed73 是 object_counting fallback；先读 docs/second-round-evaluation/ 对应模块目录
1. 必须继承 modules/base_module.py 中的 BaseModule
2. 输入/输出必须严格遵守 docs/schemas/ 中对应模块的 JSON Schema
3. 不得修改 orchestrator/ 和其他 modules/ 目录下的文件
4. 开发期模型权重、数据集、缓存和训练输出不得提交 Git
5. 单元测试放 modules/<module>/tests/
6. 两个独立模块参数量小（5M/20M），FP16直接训练，无需量化
7. 类名必须是 VisualGroundingModule / ObjectCountingModule，不得覆写 BaseModule.__call__
8. 模块不得导入或调用 orchestrator，也不得直接调用其他任务模块
9. 禁止向输入注入任何 Schema 外的 _xxx_result 字段
10. 配置只能来自全局 YAML、模块 YAML、环境变量或 CLI --set，不得硬编码路径
11. scripts/train.py 与 scripts/evaluate.py 必须提供 main(argv=None) -> int 并支持 --dry-run
12. XLRS-Bench 不得用于训练、教师伪标签生成或超参数选择
13. 复用视觉特征时只依赖 shared/vision_encoder.py；YAML 仅保存可序列化参数，测试使用 mock encoder
14. 两个模块必须支持显式 mock_mode；生产模式缺权重时必须失败，不得静默回退

【Mock 联调要求】
- visual_grounding: mock 共享 encoder，并内存构造固定随机种子的 Grounding Head 或确定性替身
- object_counting: 使用确定性 fake detector 或固定随机种子的轻量检测头，不启动完整训练图
- 不把随机初始化权重写入 weights/；mock 输出必须确定、CPU 可运行并符合 Schema

【蒸馏要求】
- 教师必须在相同数据划分和标签空间上显著强于学生基线
- 检测蒸馏至少覆盖分类、置信度和边界框；FPN 特征与计数一致性按收益选用
- 至少交付学生基线、教师基线和蒸馏结果；消融实验为建议项

【提交前验证】
- python -m pytest modules/visual_grounding/tests modules/object_counting/tests -v
- python -m pytest orchestrator/tests tests -q --import-mode=importlib
- python scripts/train_module.py --module visual_grounding --dry-run
- python scripts/evaluate.py --module object_counting --dataset VRSBench --dry-run
- python scripts/run.py --list-tools
- python scripts/accept_module.py --module visual_grounding
- python scripts/accept_module.py --module object_counting
- python scripts/accept_module.py --module visual_grounding --smoke --mock --input '<有效定位 JSON>'
- python scripts/accept_module.py --module object_counting --smoke --mock --input '<有效计数 JSON>'

【当前任务】
<具体任务描述>
```
