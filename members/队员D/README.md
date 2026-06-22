# 队员D — 视觉定位 + 目标计数

## 负责模块

| 模块 | 类型 | 训练方式 | 预估时间 |
|------|------|---------|---------|
| visual_grounding | MLLM特征 + 独立头 | FP16 | ~6h GPU |
| object_counting | 独立检测器 | FP16 + 蒸馏 | ~6h GPU |

## 开发前必读

1. `CLAUDE.md` — 项目治理规则
2. `docs/interface-spec.md` — BaseModule 接口规范
3. `docs/coding-standards.md` — 编码 + 测试 + Git 规范

> 注意：你的两个模块参数量小（5M/20M），**不需要量化训练**，直接 FP16 即可。

## 模块文档

- 视觉定位 Schema: `docs/schemas/visual-grounding.md`
- 视觉定位设计: `docs/modules/visual-grounding.md`（含GeoPix跨任务迁移）
- 目标计数 Schema: `docs/schemas/object-counting.md`
- 目标计数设计: `docs/modules/object-counting.md`（含YOLOv8-L蒸馏方案）

## 工作目录

```
modules/visual_grounding/    ← 独占
modules/object_counting/     ← 独占
```

## 教师模型（仅训练阶段使用）

| 模型 | 用途 | 获取方式 |
|------|------|---------|
| YOLOv8-L (~44M) | 目标计数蒸馏 | Ultralytics 官方预训练权重 |
| GeoPix | 视觉定位跨任务迁移 | HF: `Norman-ou/GeoPix-ft-sior_rsicap` |

> 教师模型训练完成后删除，不进入最终系统。

## 启动 Agent

将 `members/队员D/AGENT_PROMPT.md` 的内容粘贴给 Claude Code。
