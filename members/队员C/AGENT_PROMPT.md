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

【关键约束】
1. 必须继承 modules/base_module.py 中的 BaseModule
2. 输入/输出必须严格遵守 docs/schemas/ 中对应模块的 JSON Schema
3. 不得修改 orchestrator/ 和其他 modules/ 目录下的文件
4. 模型权重文件放 modules/<module>/weights/（Git LFS管理）
5. 单元测试放 modules/<module>/tests/
6. 两个模块都用 8-bit QLoRA 训练，仅保存 LoRA adapter (~40MB/个)

【当前任务】
<具体任务描述>
```
