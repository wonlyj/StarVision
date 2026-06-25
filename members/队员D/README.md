# 队员D — 视觉定位 + 目标计数

## 负责模块

| 模块 | 类型 | 训练方式 | 预估时间 |
|------|------|---------|---------|
| visual_grounding | MLLM特征 + 独立头 | FP16 | ~6h GPU |
| object_counting | 独立检测器 | FP16 + 蒸馏 | ~6h GPU |

## 开发前必读

1. `CLAUDE.md` — 项目治理规则
2. `README.md` — 统一运行、训练与评测入口
3. `orchestrator/src/execution.py` — `task_id`、依赖和 `input_bindings` 契约
4. `configs/loader.py` — 配置合并和命令行覆盖规则
5. `docs/interface-spec.md` — BaseModule 接口规范
6. `docs/coding-standards.md` — 编码 + 测试 + Git 规范
7. `docs/training-guide.md` — 训练环境与统一入口
8. `docs/git-management.md` — 分支和 PR 规则

开始开发前，在自己的功能分支执行：

```bash
git fetch origin
git rebase origin/main
```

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
| DOTA 预训练 OBB 检测器 | 目标计数蒸馏 | 在锁定的 Ultralytics/MMRotate 版本中选择，并在目标数据划分上复现 |
| GeoPix | 视觉定位跨任务迁移 | HF: `Norman-ou/GeoPix-ft-sior_rsicap` |

> 教师模型训练完成后删除，不进入最终系统。

XLRS-Bench 仅用于最终压力评测，不得进入训练、教师伪标签生成或超参数选择。检测蒸馏至少评估分类、置信度和边界框输出；FPN 特征对齐与计数一致性损失按验证收益选用。

视觉定位模块不得导入调度中心。若复用 MLLM 视觉特征，只能通过 `shared/vision_encoder.py` 的共享抽象获取；配置文件仅保存编码器类型、模型路径等可序列化参数，不能保存 Python encoder 实例。单元测试使用 mock encoder。

## 集成契约

- 类名必须分别为 `VisualGroundingModule` 和 `ObjectCountingModule`。
- 不得覆写 `BaseModule.__call__`。
- 不得向输入中注入任何 Schema 外的 `_xxx_result` 字段。
- 模块不得直接调用其他任务模块或 `orchestrator`。
- 配置仅来自全局 YAML、模块 YAML 和 CLI `--set`；不得硬编码本机路径。
- `scripts/train.py` 与 `scripts/evaluate.py` 必须暴露 `main(argv=None) -> int`，并支持 `--dry-run`。
- 开发期权重、数据集、缓存和训练输出不得提交 Git。

## PR 前验证

```bash
python -m pytest modules/visual_grounding/tests modules/object_counting/tests -v
python -m pytest orchestrator/tests tests -q --import-mode=importlib
python scripts/train_module.py --module visual_grounding --dry-run
python scripts/evaluate.py --module object_counting --dataset VRSBench --dry-run
python scripts/run.py --list-tools
python scripts/accept_module.py --module visual_grounding
python scripts/accept_module.py --module object_counting
```

### Mock smoke（训练前必须完成）

- `visual_grounding`：mock 共享视觉编码器，并在内存中构造固定随机种子的 Grounding
  Head 或确定性替身，返回合法归一化边界框。
- `object_counting`：使用确定性 fake detector 或固定随机种子的轻量检测头，返回固定
  检测框与计数。无需启动完整 YOLO 训练图，也不保存随机权重到 `weights/`。
- 两个模块在生产模式缺权重时都必须明确失败。

```bash
python scripts/accept_module.py --module visual_grounding \
  --smoke --mock \
  --input '{"image":"modules/visual_grounding/tests/fixtures/scene.png","referring_expression":"左侧建筑"}'

python scripts/accept_module.py --module object_counting \
  --smoke --mock \
  --input '{"image":"modules/object_counting/tests/fixtures/scene.png","object_type":"building"}'
```

## 启动 Agent

将 `members/队员D/AGENT_PROMPT.md` 的内容粘贴给 Claude Code。
