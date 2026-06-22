# 队员C — 图像描述 + 视觉问答

## 负责模块

| 模块 | 类型 | 训练方式 | 预估时间 |
|------|------|---------|---------|
| image_captioning | MLLM LoRA | 8-bit QLoRA | ~4h GPU |
| visual_qa | MLLM LoRA | 8-bit QLoRA | ~4h GPU |

## 开发前必读

1. `CLAUDE.md` — 项目治理规则
2. `docs/interface-spec.md` — BaseModule 接口规范
3. `docs/coding-standards.md` — 编码 + 测试 + Git 规范
4. `docs/training-guide.md` — 8-bit QLoRA 训练指南（必读！）

## 模块文档

- 图像描述 Schema: `docs/schemas/image-captioning.md`
- 图像描述设计: `docs/modules/image-captioning.md`
- VQA Schema: `docs/schemas/visual-qa.md`
- VQA 设计: `docs/modules/visual-qa.md`（含10类问题详解）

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

可用 GeoPix 模型生成额外的软标签，提升训练数据质量。参见 `docs/基础MLLM选型与教师模型研究报告.html`。

## 启动 Agent

将 `members/队员C/AGENT_PROMPT.md` 的内容粘贴给 Claude Code。
