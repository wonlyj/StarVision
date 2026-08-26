# 星瀚智算 — StarVision

> **面向太空计算的多模态遥感智能解译系统**
> 赛题：XH-202603 | 架构：MLLM调度中心 + 独立任务模块（工具调用式多模态Agent系统）

---

## 当前状态（2026-08-26）

原有六个任务模块都保留第一轮训练与本机固定样本证据。其中五个模块已经完成第二轮训练交付、
队长候选审批、RTX 5060 本机部署测评、默认路径替换和默认路径真实验收；`image_captioning`
未参加本次五模块第二轮，继续使用第一轮 adapter。

| 模块 | 当前生产候选 | 当前状态 |
|------|----------|--------|
| `change_detection` | supervised seed42 → `change_detector.pth` | 1,333 条 LEVIR-MCI val 重复复测完成，默认路径验收通过；distill seed17 保留为对比证据。 |
| `change_captioning` | seed17 rank32 attention-only → `weights/lora_adapter` | 第二轮 adapter 已替换，30 条本机部署测评和默认路径验收通过。 |
| `image_captioning` | 第一轮 adapter → `weights/lora_adapter` | 不属于本次第二轮；保留第一轮真实验收，继续复查指标口径、样例和耗时。 |
| `visual_qa` | clean_weak_rebalance_v1 seed42 → `weights/lora_adapter` | 第二轮 adapter 已替换，48 条本机部署测评和默认路径验收通过。 |
| `visual_grounding` | seed3407 best-mean-IoU → `grounding_head.pth` | 第二轮权重已替换，100 条本机部署测评和默认路径验收通过。 |
| `object_counting` | distill seed17 → `object_detector.pth` | 第二轮权重和默认路径验收不变；运行时新增大图分块、显式区域、软颜色评分和带框结果，seed73 保留为 fallback。 |
| `scene_classification` | B1 seed17，任务专属 MiT-B0 + 分类头 | NWPU-RESISC45 test Accuracy 0.948254；默认路径真实验收通过。 |
| `semantic_segmentation` | B1 seed42，任务专属 MiT-B0 + 多尺度分割头 | Potsdam 整 tile mIoU 0.682298；默认路径真实验收通过。 |
| `disaster_assessment` | 共享 Qwen + 双时相适配器 + 证据头 + 灾害 LoRA | 模块、训练/评测入口、后端和前端已实现；R0 数据许可未关闭，真实 head/LoRA 未训练，当前仅代码与 mock 闭环。 |

两个新增模块已经纳入 `configs/default.yaml`；`configs/scene-segmentation.yaml` 保留为显式
联调 overlay。两个 MiT-B0 encoder 共享架构但训练后 SHA256 不同，当前按两份参数实例计费。

当前证据总入口是 `docs/second-round-evaluation/README.md`，八模块训练记录位于
`docs/training-results/`。本机固定样本结果主要证明部署兼容性；除变化检测的 1,333 条复测外，
不得将其写成队长本机官方全量质量测评。训练机完整 val 与本机部署验收应分栏引用。

当前权重目录不等于最终 INT4 发布包。比赛报告前仍需重新测量最终发布介质、系统级常驻显存、
复合请求峰值和端到端延迟，详见 `系统资源估算与可行性分析.md`。

### 前后端开发状态

原八模块后端已经完成初步开发并通过 PR #44 合入 `main`。本地灾害功能分支已扩展为九模块能力
目录。当前后端包括 FastAPI 控制面、SQLite 持久任务与事件、REST/SSE、Session/Conversation/
Asset/Artifact 资源接口、九模块统一异步
执行接口，以及独立的单 GPU Worker。语义分割、目标计数和视觉定位的可视化结果通过 Artifact
下载地址提供；目标计数支持大图分块、显式区域和可选颜色条件，视觉定位结果会回显对应的指代表达。详细设计见
[`docs/runtime-visualization-and-color-filtering.md`](docs/runtime-visualization-and-color-filtering.md)。版本化接口契约位于
`backend/openapi-v1.json`，后端
安装、启动和联调说明见 `backend/README.md`。

React + TypeScript 前端原八模块已通过 PR #48 合入 `main`；本地灾害功能分支已按同一 REST/SSE
契约补齐第九模块入口、双时相表单和灾害证据工作台。前端提供受控
资产上传、自动路由、显式模块执行、任务快照与 SSE、取消、刷新恢复、资源舱和 Artifact 结果
展示。PR #46、#47 分别补齐可视化/计数能力与输出语言/请求映射合同。前端不得直接调用模型
模块或 `StarVisionAgent`。

“前后端初步开发完成”不等于“系统生产验收完成”。当前自动化门禁与 Fake Worker 浏览器闭环
已经通过；仍须使用最终 CUDA、基座、原八模块默认权重和受控样例完成浏览器到 Real Worker 的
逐模块端到端验收，并补齐系统级延迟、存储、冷启动和峰值显存测量。
灾害模块还须先关闭 R0、训练并审批 head/LoRA，才能进入同一真实验收范围。

## 快速开始

```bash
# 1. 克隆仓库
git clone <repo-url>
cd StarVision

# 2. 创建虚拟环境
conda create -n starvision python=3.11 -y
conda activate starvision

# 3. 安装依赖
python -m pip install -r requirements.txt

# 需要运行 Web API、Worker 或后端测试的成员再安装
python -m pip install -r backend/requirements.txt

# 安装前端锁定依赖
cd frontend
npm ci
cd ..

# 4. 验证系统
python -c "from modules.base_module import BaseModule; print('OK')"

# 5. 获取基座模型
# 详见 models/README.md
# 方式A: 从 ModelScope 下载
# 方式B: 团队成员互传（U盘/移动硬盘）
```

Windows 队员可先激活各自的 `starvision` 环境，再使用 `python -m pip check`。不要把任一
队员电脑的绝对解释器、数据集或权重路径写入共享配置和复现命令。

Windows 完整系统可以双击仓库根目录的 `启动StarVision真实模型.cmd`。启动器按显式
`-PythonExe`、项目 `.venv`、本机 `STARVISION_PYTHON`、PATH 中的 `python` 依次选择解释器；
首次使用先运行 `scripts/launch-starvision-real.ps1 -ValidateOnly`。其他平台或需要独立排错时，
按 `frontend/联调指南.md` 分别启动 API、Real/Fake Worker 与前端。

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

# 复现已完成的受控轮次，使用 docs/training-execution/ 中的冻结归档，
# 并先恢复其记录的历史源码身份；基于当前代码的新训练必须创建新轮次包。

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
  --output docs/first-round-evaluation/acceptance/image_captioning.json
```

配置默认从 `configs/default.yaml` 加载。命令行可通过
`--set system.device=cpu` 覆盖配置；环境变量使用
`STARVISION__SYSTEM__DEVICE=cpu` 格式。

各模块的 `scripts/train.py` 和 `scripts/evaluate.py` 应提供
`main(argv=None) -> int`，供统一入口调用。模块尚未实现时，统一入口会返回明确错误，
不会将空占位脚本视为成功。

四个 LoRA 模块（含灾害评估）通过 `shared/mllm_runtime.py` 共享同一 MLLM 基座。运行时默认只保留
一个已加载 adapter，并在完整推理会话期间锁定 adapter 切换；调度中心使用无 adapter
会话，避免任务 adapter 污染意图解析和回复生成。

`--mock` 只用于接口联调。模块必须显式读取 `mock_mode`，在内存中
构造确定性的轻量测试替身；生产模式下缺少权重或 adapter 必须返回明确错误。

训练产物交付后必须补 `accept_module.py --real` 真实权重/adapter 验收，报告保存在对应轮次
评测目录。`--smoke --mock` 只能证明接口闭环，不能替代真实模型路径。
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
├── 启动StarVision真实模型.cmd   # Windows 一键启动 API、Real Worker 与前端
│
├── backend/                   # Web 后端：FastAPI 控制面 + SQLite + SSE + GPU Worker
│   ├── api/                   # HTTP API 与 Schema
│   ├── application/           # Session、资源与任务用例
│   ├── domain/                # 领域模型和九模块能力目录
│   ├── infrastructure/        # SQLite WAL 持久化
│   ├── worker/                # Fake/Real Worker
│   ├── tests/                 # 后端测试
│   └── openapi-v1.json        # 前后端版本化接口契约
│
├── frontend/                  # React + TypeScript 三栏工作台
│   ├── src/                   # 页面、组件、REST/SSE 客户端与展示映射
│   ├── public/                # 前端静态素材
│   ├── README.md              # 前端能力与开发入口
│   └── 联调指南.md             # 前后端启动、认证与九模块联调
│
├── docs/                      # 项目文档
│   ├── README.md              # 文档总索引
│   ├── interface-spec.md      # BaseModule 接口规范
│   ├── coding-standards.md    # 编码规范
│   ├── compliance-checklist.md
│   ├── training-guide.md      # 8-bit QLoRA 训练指南
│   ├── training-execution/    # 受控 4090 训练执行包
│   ├── git-management.md      # Git 仓库管理约束
│   ├── training-results/      # 八模块训练摘要和轮次口径
│   ├── first-round-evaluation/
│   ├── second-round-evaluation/
│   ├── second-round-improvement/
│   ├── archive/               # 已执行历史计划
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
│   ├── object_counting/
│   ├── scene_classification/
│   ├── semantic_segmentation/
│   └── disaster_assessment/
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
| 队员A/队长 | 后端 + 调度中心 + 系统集成 |
| 队员B | 变化检测 + 变化描述 |
| 队员C | 图像描述 + 视觉问答 |
| 队员D | 视觉定位 + 目标计数 |

## 文档阅读顺序

1. `CLAUDE.md` — 了解项目治理规则
2. `README.md` 本节和“统一入口” — 了解运行、训练与评测命令
3. `docs/README.md` — 区分当前结论、历史计划和评测证据
4. `backend/README.md` 与 `backend/openapi-v1.json` — 了解 API/Worker 契约
5. `frontend/README.md` 与 `frontend/联调指南.md` — 了解浏览器工作台和完整联调流程
6. `orchestrator/src/execution.py` — 理解任务身份、依赖和结果绑定
7. `configs/loader.py` — 理解配置覆盖规则
8. `约束文档.md` — 查看约束索引
9. `docs/interface-spec.md` — 阅读 BaseModule 接口规范
10. `docs/git-management.md` — 阅读 Git 仓库管理约束
11. `members/<你的角色>/README.md` — 查看你的专属开发指南
