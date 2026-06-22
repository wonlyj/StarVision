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
- docs/git-management.md（Git 仓库管理约束 + AI Agent 规则）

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
- 训练数据: VRSBench + MME-RealWorld RS + XLRS-Bench (计数子集)
- JSON Schema: docs/schemas/object-counting.md
- 详细设计: docs/modules/object-counting.md（含YOLOv8-L蒸馏方案）
- 模型: YOLO-Nano (~5M)
- 训练方式: FP16 直接训练（仅5M，无需量化）
- 评测指标: Accuracy, MAE, RMSE

【关键约束】
1. 必须继承 modules/base_module.py 中的 BaseModule
2. 输入/输出必须严格遵守 docs/schemas/ 中对应模块的 JSON Schema
3. 不得修改 orchestrator/ 和其他 modules/ 目录下的文件
4. 模型权重文件放 modules/<module>/weights/（Git LFS管理）
5. 单元测试放 modules/<module>/tests/
6. 两个独立模块参数量小（5M/20M），FP16直接训练，无需量化

【当前任务】
<具体任务描述>
```
