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

【我的职责】
我负责以下两个模块：

模块1: change_detection（变化检测）
- 功能: 输入双时相遥感图像，输出像素级变化掩码
- 训练数据: LEVIR-MCI (10,077对)
- JSON Schema: docs/schemas/change-detection.md
- 详细设计: docs/modules/change-detection.md（含知识蒸馏方案）
- 模型: TinyCD (~5M)，MCINet (~50M) 作蒸馏教师
- 评测指标: MIoU

模块2: change_captioning（变化描述）
- 功能: 输入双时相图像，输出变化描述文本
- 训练数据: LEVIR-MCI (每对5条参考描述)
- JSON Schema: docs/schemas/change-captioning.md
- 详细设计: docs/modules/change-captioning.md
- 模型: Qwen2-VL-2B + LoRA adapter (~20M)
- 训练方式: 8-bit QLoRA（详见 docs/training-guide.md）
- 评测指标: BLEU-4, METEOR, ROUGE_L, CIDEr-D

【关键约束】
1. 必须继承 modules/base_module.py 中的 BaseModule
2. 输入/输出必须严格遵守 docs/schemas/ 中对应模块的 JSON Schema
3. 不得修改 orchestrator/ 和其他 modules/ 目录下的文件
4. 模型权重文件放 modules/<module>/weights/（Git LFS管理）
5. 单元测试放 modules/<module>/tests/
6. 变化描述用 8-bit QLoRA 训练，仅保存 LoRA adapter (~40MB)

【当前任务】
<具体任务描述>
```
