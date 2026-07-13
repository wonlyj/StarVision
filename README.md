# 星瀚智算 — StarVision

> **面向太空计算的多模态遥感智能解译系统**
> 赛题：XH-202603 | 架构：MLLM调度中心 + 独立任务模块（工具调用式多模态Agent系统）

---

## 当前状态（2026-07-13）

队长口径：当前 6 个任务模块均已回传第一轮训练结果产物，统一视为“第一轮训练结束”。这只是训练阶段闭环标志，不代表最终效果达标、默认生产路径已全部落位或比赛提交可用。后续工作进入真实验收、默认路径对齐和第二轮质量改进。

| 模块 | 第一轮结束标志 | 第二轮提醒 |
|------|----------|--------|
| `change_detection` | 监督基线和 Change-Agent 蒸馏产物均已交付。 | 优先使用 `change_detector_ca_best_distill.pth`；默认配置需显式指向或重命名，并继续冲刺 MIoU 目标。 |
| `change_captioning` | LoRA adapter 已放入默认本机路径。 | 仍需归档默认路径 `--real` 验收；第二轮 English-first 紧凑 LoRA 工程与受控 4090 执行包已合并，正式基线、筛选、3-seed、完整 val、资源测量和最终 adapter 尚未开始。 |
| `image_captioning` | LoRA adapter 已放入默认路径并已有真实验收报告。 | 继续整理展示样例、复查指标口径并优化真实推理耗时。 |
| `visual_qa` | LoRA adapter 已放入默认路径，已有交付包路径真实验收。 | 仍需归档默认 adapter 路径复验；第二轮 answer-only 修正、题型口径修正与受控 4090 执行包已合并，正式筛选、3-seed、完整 val、资源测量和最终 adapter 尚未开始。 |
| `visual_grounding` | `grounding_head.pth` 已放入默认路径，训练链路已跑通。 | 第二轮 VG-Head v2 与受控 4090 执行包已合并；正式筛选、3-seed、完整 val 和最终权重尚未开始。 |
| `object_counting` | 监督基线与 yolov8x-obb 蒸馏对比产物均已交付，监督候选已放入模块 `weights/`。 | 第二轮工程与受控 4090 执行包已合并；默认 `object_detector.pth` 尚未对齐，正式搜索、3-seed、完整 val 尚未开始。 |

训练结果和真实验收记录见 `docs/training-results/`。资源口径见
`系统资源估算与可行性分析.md`：当前本机训练产物不等同于最终 INT4 部署包，比赛报告前必须重新测量文件大小、真实推理耗时和峰值显存。

`change_captioning`、`visual_qa`、`visual_grounding` 与 `object_counting` 的第二轮正式训练必须从各自的
`docs/training-execution/<module>-round2/README.md` 启动。执行包均要求按固定阶段回传完整证据并通过人工
选型门禁；不得把小样本 smoke、开发机 dry-run 或 init-only 当作正式结果。

## 快速开始

```bash
# 1. 克隆仓库
git clone <repo-url>
cd StarVision

# 2. 创建虚拟环境
conda create -n starvision python=3.11 -y
conda activate starvision

# 3. 安装依赖
pip install -r requirements.txt

# 4. 验证系统
python -c "from modules.base_module import BaseModule; print('OK')"

# 5. 获取基座模型
# 详见 models/README.md
# 方式A: 从 ModelScope 下载
# 方式B: 团队成员互传（U盘/移动硬盘）
```

队长 Windows 本机已验证的解释器为：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' -m pip check
```

其他队员应使用自己机器上的项目环境，不要把队长电脑绝对路径写入共享配置或训练命令。

## 统一入口

```bash
# 查看当前已经实现并可注册的模块
python scripts/run.py --list-tools

# 自然语言推理
python scripts/run.py \
  --query "图中有多少艘船？" \
  --image image=examples/ships.png

# 双时相推理
python scripts/run.py \
  --query "检测并描述两期图像的变化" \
  --image image_t1=examples/before.png \
  --image image_t2=examples/after.png

# 训练与评测分发
python scripts/train_module.py --module change_detection --precision fp16
python scripts/evaluate.py --module change_detection --dataset LEVIR-MCI

# 四个已有受控执行包的模块不使用上述泛用分发命令；
# 以 docs/training-execution/<module>-round2/README.md 的受控执行包为唯一入口。

# 仅检查分发计划，不实际执行
python scripts/train_module.py --module change_detection --dry-run
python scripts/evaluate.py --module all --dataset all --dry-run

# 模块集成验收（静态契约 + 模块脚本 dry-run）
python scripts/accept_module.py --module change_detection

# 使用样例输入执行 mock smoke 验收
python scripts/accept_module.py \
  --module object_counting \
  --smoke \
  --mock \
  --input '{"image":"examples/ships.png","object_type":"ship"}'

# 训练产物交付后的真实权重/adapter 验收
python scripts/accept_module.py \
  --module image_captioning \
  --real \
  --input-file modules/image_captioning/tests/fixtures/smoke_input.json \
  --output docs/training-results/image_captioning_real_acceptance.json
```

配置默认从 `configs/default.yaml` 加载。命令行可通过
`--set system.device=cpu` 覆盖配置；环境变量使用
`STARVISION__SYSTEM__DEVICE=cpu` 格式。

各模块的 `scripts/train.py` 和 `scripts/evaluate.py` 应提供
`main(argv=None) -> int`，供统一入口调用。模块尚未实现时，统一入口会返回明确错误，
不会将空占位脚本视为成功。

三个 LoRA 模块通过 `shared/mllm_runtime.py` 共享同一 MLLM 基座。运行时默认只保留
一个已加载 adapter，并在完整推理会话期间锁定 adapter 切换；调度中心使用无 adapter
会话，避免任务 adapter 污染意图解析和回复生成。

`--mock` 只用于接口联调。模块必须显式读取 `mock_mode`，在内存中
构造确定性的轻量测试替身；生产模式下缺少权重或 adapter 必须返回明确错误。

训练产物交付后必须补 `accept_module.py --real` 真实权重/adapter 验收，报告保存在
`docs/training-results/`。`--smoke --mock` 只能证明接口闭环，不能替代真实模型路径。
蒸馏模块必须交付 teacher 使用记录和 baseline 对比；如果蒸馏低于监督基线，应采用验证集上更优的权重并记录原因。teacher 权重、teacher logits、
soft masks、pseudo labels、训练输出和中间 checkpoint 不进入普通 Git。未达标模块必须进入重训、调参或代码修复闭环，并在训练结果文档中记录。

## 项目结构

```
StarVision/
├── CLAUDE.md                  # 项目治理（AI Agent 入口）
├── README.md                  # 本文件
├── 约束文档.md                 # 文档索引 + 约束总则
├── 系统的模块化架构.md          # 完整架构设计
├── 模块开发模板.md              # 新模块开发模板
├── 系统资源估算与可行性分析.md    # 资源估算报告
├── .gitignore / .gitattributes
├── requirements.txt
│
├── docs/                      # 项目文档
│   ├── interface-spec.md      # BaseModule 接口规范
│   ├── coding-standards.md    # 编码规范
│   ├── compliance-checklist.md
│   ├── training-guide.md      # 8-bit QLoRA 训练指南
│   ├── training-execution/    # 受控 4090 训练执行包
│   ├── git-management.md      # Git 仓库管理约束
│   ├── training-results/      # 训练摘要、真实验收报告和未达标闭环
│   ├── schemas/               # 模块 JSON Schema
│   └── modules/               # 模块详细设计
│
├── members/                   # 队员定制化文档
│   ├── 队员B/                 # 变化检测 + 变化描述
│   ├── 队员C/                 # 图像描述 + 视觉问答
│   └── 队员D/                 # 视觉定位 + 目标计数
│
├── modules/                   # 任务模块代码
│   ├── base_module.py         # 模块基类（接口契约）
│   ├── change_detection/
│   ├── change_captioning/
│   ├── image_captioning/
│   ├── visual_qa/
│   ├── visual_grounding/
│   └── object_counting/
│
├── orchestrator/              # 调度中心
├── shared/                    # 共享组件
├── configs/                   # 全局配置
├── scripts/                   # 统一推理/训练/评测入口
├── models/                    # 模型获取说明
├── datasets/                  # 数据集（不入仓库）
└── tests/                     # 集成测试
```

## 团队成员

| 角色 | 职责 |
|------|------|
| 队员A | 架构负责人 — 调度中心 + 系统集成 |
| 队员B | 变化检测 + 变化描述 |
| 队员C | 图像描述 + 视觉问答 |
| 队员D | 视觉定位 + 目标计数 |

## 文档阅读顺序

1. `CLAUDE.md` — 了解项目治理规则
2. `README.md` 本节和“统一入口” — 了解运行、训练与评测命令
3. `orchestrator/src/execution.py` — 理解任务身份、依赖和结果绑定
4. `configs/loader.py` — 理解配置覆盖规则
5. `约束文档.md` — 查看文档索引，按需跳转
6. `docs/interface-spec.md` — 阅读 BaseModule 接口规范
7. `docs/git-management.md` — 阅读 Git 仓库管理约束
8. `members/<你的角色>/README.md` — 查看你的专属开发指南
