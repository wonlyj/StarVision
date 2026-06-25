# 队员B — 变化检测 + 变化描述

## 负责模块

| 模块 | 类型 | 训练方式 | 预估时间 |
|------|------|---------|---------|
| change_detection | 独立CNN | FP16 + 知识蒸馏 | ~10h GPU |
| change_captioning | MLLM LoRA | 8-bit QLoRA | ~4h GPU |

## 开发前必读

1. `CLAUDE.md` — 项目治理规则
2. `README.md` — 统一运行、训练与评测入口
3. `orchestrator/src/execution.py` — `task_id`、依赖和 `input_bindings` 契约
4. `configs/loader.py` — 配置合并和命令行覆盖规则
5. `docs/interface-spec.md` — BaseModule 接口规范
6. `docs/coding-standards.md` — 编码 + 测试 + Git 规范
7. `docs/training-guide.md` — QLoRA 训练指南
8. `docs/git-management.md` — 分支和 PR 规则

开始开发前，在自己的功能分支同步最新 `main`：

```bash
git fetch origin
git rebase origin/main
```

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
| MCI model | 变化检测蒸馏 | 官方 Change-Agent 仓库；必须在相同 LEVIR-MCI 划分和标签空间复现 |
| SkySense backbone (~600M) | 变化检测多教师蒸馏 | CVPR 2024, 权重已开源 |

> 教师模型训练完成后删除，不进入最终系统。

蒸馏交付至少包含学生基线、教师基线和蒸馏结果；消融实验为建议项。教师必须在相同验证集上显著优于学生基线，否则不得仅因模型更大就作为教师。

变化描述模块必须从 `_load_model()` 返回
`shared.mllm_runtime.get_shared_mllm_handle()` 创建的句柄，不能自行重新加载 Qwen2-VL
基座，也不能把任务回传给调度中心。句柄负责本模块 adapter 的按需加载和串行切换。

## 集成契约

- 类名必须分别为 `ChangeDetectionModule` 和 `ChangeCaptioningModule`。
- 不得覆写 `BaseModule.__call__`。
- 不得向输入中注入 `_change_detection_result` 等 Schema 外字段；跨任务结果只由调度中心通过 `input_bindings` 绑定到目标 Schema 已声明字段。
- 模块不得导入或调用 `orchestrator`，也不得直接调用其他任务模块。
- 模块配置来自 `configs/default.yaml`、模块 YAML 和 CLI `--set`，不得硬编码数据集、权重或设备路径。
- `scripts/train.py` 与 `scripts/evaluate.py` 必须暴露 `main(argv=None) -> int`，并支持 `--dry-run`。
- 开发期权重、数据集、缓存和训练输出不得提交 Git。

## PR 前验证

```bash
python -m pytest modules/change_detection/tests modules/change_captioning/tests -v
python -m pytest orchestrator/tests tests -q --import-mode=importlib
python scripts/train_module.py --module change_detection --dry-run
python scripts/evaluate.py --module change_captioning --dataset LEVIR-MCI --dry-run
python scripts/run.py --list-tools
python scripts/accept_module.py --module change_captioning
```

## 骨架联调后的训练前整改

队长完成骨架联调后，真实训练代码必须继续解决以下事项：

- `modules/change_detection/README.md` 和
  `modules/change_captioning/README.md` 必须补齐模块功能、配置、mock、生产权重和验收示例。
- 变化描述调用 Qwen2-VL processor 时，文本必须通过 chat template 包含两张图对应的
  image content/image token；不能只传普通文本和 `images=[t1, t2]`。测试必须断言
  processor 输出中的图像 token 数与输入图像数匹配。
- 变化描述真实生成后只解码新增 token，不能把输入 prompt 一并解码为 caption。
- 中文 `word_count` 必须按文档约定实现并测试，不能把整句连续中文统计为 1。
- `train.py`、`evaluate.py` 从 dry-run 骨架升级为真实实现后，先完成小样本过拟合和
  少量 step smoke，再提交训练代码 PR，最后到 AutoDL 正式训练。

### Mock smoke（训练前必须完成）

- `change_captioning`：`mock_mode=true` 时返回确定性的 Dummy MLLM handle，模拟
  processor 和 `generate()`；不得因 adapter 不存在而使用裸 MLLM。生产模式缺 adapter
  必须失败。
- `change_detection`：`mock_mode=true` 时在内存中构造固定随机种子的 TinyCD 或等价
  轻量替身，不保存随机权重到 `weights/`。输出变化掩码和统计必须确定且符合 Schema。

```bash
python scripts/accept_module.py --module change_detection \
  --smoke --mock \
  --input-file modules/change_detection/tests/fixtures/smoke_input.json

python scripts/accept_module.py --module change_captioning \
  --smoke --mock \
  --input-file modules/change_captioning/tests/fixtures/smoke_input.json
```

## 启动 Agent

将 `members/队员B/AGENT_PROMPT.md` 的内容粘贴给 Claude Code。
