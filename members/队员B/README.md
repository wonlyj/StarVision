# 队员B — 变化检测 + 变化描述

## 负责模块

| 模块 | 类型 | 训练方式 | 预估时间 |
|------|------|---------|---------|
| change_detection | 独立CNN | FP16 + 知识蒸馏 | ~10h GPU |
| change_captioning | MLLM LoRA | 8-bit QLoRA | ~4h GPU |

## 开发前必读

1. `CLAUDE.md` — 项目治理规则
2. `docs/interface-spec.md` — BaseModule 接口规范
3. `docs/coding-standards.md` — 编码 + 测试 + Git 规范
4. `docs/training-guide.md` — 8-bit QLoRA 训练指南

## 模块文档

- 变化检测 Schema: `docs/schemas/change-detection.md`
- 变化检测设计: `docs/modules/change-detection.md`（含蒸馏方案）
- 变化描述 Schema: `docs/schemas/change-captioning.md`
- 变化描述设计: `docs/modules/change-captioning.md`

## 工作目录

```
modules/change_detection/    ← 独占
modules/change_captioning/   ← 独占
```

## 教师模型（仅训练阶段使用）

| 模型 | 用途 | 获取方式 |
|------|------|---------|
| MCINet (~50M) | 变化检测蒸馏 | LEVIR-CC 官方仓库，需在 LEVIR-MCI 上训练 ~8h |
| SkySense backbone (~600M) | 变化检测多教师蒸馏 | CVPR 2024, 权重已开源 |

> 教师模型训练完成后删除，不进入最终系统。

## 启动 Agent

将 `members/队员B/AGENT_PROMPT.md` 的内容粘贴给 Claude Code。
