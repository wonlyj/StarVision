# 星瀚智算 — StarVision

> **面向太空计算的多模态遥感智能解译系统**
> 赛题：XH-202603 | 架构：MLLM调度中心 + 独立任务模块（工具调用式多模态Agent系统）

---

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

# 仅检查分发计划，不实际执行
python scripts/train_module.py --module change_detection --dry-run
python scripts/evaluate.py --module all --dataset all --dry-run

# 模块集成验收（静态契约 + 模块脚本 dry-run）
python scripts/accept_module.py --module change_detection

# 使用样例输入执行 smoke 验收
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

`--mock` 只用于尚未训练权重时的接口联调。模块必须显式读取 `mock_mode`，在内存中
构造确定性的轻量测试替身；生产模式下缺少权重或 adapter 必须返回明确错误。

训练产物交付后必须补 `accept_module.py --real` 真实权重/adapter 验收，报告保存在
`docs/training-results/`。`--smoke --mock` 只能证明接口闭环，不能替代真实模型路径。
蒸馏模块必须交付 teacher 使用记录和 baseline 对比；teacher 权重、teacher logits、
soft masks、pseudo labels、训练输出和中间 checkpoint 不进入普通 Git。第一轮训练
未达标模块必须进入重训、调参或代码修复闭环，并在训练结果文档中记录。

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
