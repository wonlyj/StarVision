# CLAUDE.md — 星瀚智算 项目治理文件

> **项目名称**：星瀚智算 —— 面向太空计算的多模态遥感智能解译系统
> **赛题**：XH-202603 面向太空智算的多模态遥感大模型应用探索
> **架构范式**：MLLM调度中心 + 独立任务模块（工具调用式多模态Agent系统）
> **最后更新**：2026年8月26日

---

## 1. 项目核心约束（所有 Agent 必须遵守）

### 1.1 最高优先级原则

```
原则0: 本文件是项目"宪法"。所有代码产出必须符合本文件规定。
原则1: 所有模块必须继承 BaseModule 基类，不得绕过接口规范。
原则2: 模块间不得直接相互调用。所有跨模块通信必须通过调度中心。
原则3: 模块的输入/输出必须严格遵守其 JSON Schema，不得添加未定义的字段。
原则4: 开发期模型权重文件不入 Git 仓库；最终发布权重由队长统一决定 Git LFS 或 HuggingFace Hub 方案。
原则5: 每个模块必须有单元测试，测试文件位于 modules/<module>/tests/。
原则6: 共享文档、脚本和配置不得绑定任一队员的盘符、用户目录或解释器绝对路径；使用仓库相对路径、环境变量或 <PLACEHOLDER>。
原则7: 已完成轮次的冻结训练包属于历史身份，不得为追随当前 main 而刷新哈希；当前代码的新训练必须创建新轮次包。
```

### 1.2 轻量化指标（分级目标）

> 比赛官方未给出硬性参数上限，评分要求"任务性能与模型尺寸的最佳平衡"（尺寸维度占 40/100 分）。
> 以下为自定分级目标——优先冲刺目标值，精度不达标时允许放宽至上限。

| 约束项 | 🎯 目标 | ⚠️ 上限 | 说明 |
|--------|---------|---------|------|
| 调度中心 MLLM 参数量 | ≤ 2B | ≤ 2.5B | 目标 INT4 ~1.5GB；上限如 Qwen3-VL-4B 需评估 |
| 单个独立工具模块参数量 | ≤ 20M | ≤ 30M | 仅变化检测/视觉定位/目标计数 |
| 系统总权重文件大小 | ≤ 2GB | ≤ 2.5GB | 含 INT4 MLLM + LoRA + 独立模块 |
| 推理峰值显存 | ≤ 6GB | ≤ 8GB | Lazy loading 后的复合任务峰值 |

> **当前资源口径（2026-08-07）**：以上是最终部署目标，不等于队长本机训练产物大小。
> 历史测量中，`modules/*/weights/` 下本机文件合计约 702.631 MiB，本地
> `models/Qwen2-VL-2B-Instruct/` 约 4.13 GiB；最终提交前必须重新量化/打包并测量真实
> 文件大小、推理耗时和峰值显存。详见 `系统资源估算与可行性分析.md`。

> **当前训练交付口径（2026-08-07）**：原六模块第一轮证据继续保留。`change_detection`、
> `change_captioning`、`visual_qa`、`visual_grounding` 和 `object_counting` 已完成第二轮训练
> 交付、候选审批、本机部署测评、默认路径替换和默认路径真实验收；`image_captioning` 未参加
> 本次五模块第二轮，继续使用第一轮 adapter。`scene_classification` 和
> `semantic_segmentation` 已完成 B1 训练交付、默认路径部署和真实验收。八模块当前选择、
> SHA256 与验收口径以 `docs/second-round-evaluation/` 和 `docs/training-results/` 为准。

> **当前系统开发口径（2026-08-17）**：八模块后端已通过 PR #44 合入 `main`。`backend/`
> 已提供 FastAPI 控制面、SQLite 持久任务/事件、REST/SSE、Session/Conversation/Asset/
> Artifact 资源接口，以及单 GPU Worker 执行边界。React + TypeScript 前端已通过 PR #48
> 合入 `main`，并以 `backend/openapi-v1.json` 为版本化契约完成八模块 Web 工作台初步集成。
> PR #46、#47 的可视化、颜色计数、输出语言和请求映射合同已经由前端消费。前后端初步开发
> 完成不等于整套系统最终验收；仍需执行浏览器到真实 Worker 的八模块端到端验收和最终资源测量。

> **灾害模块增量口径（2026-08-26）**：本地功能分支已按“共享 Qwen 视觉骨干 + 双时相灾害
> 适配器 + 分类/分割证据头 + 灾害 LoRA”完成 `disaster_assessment` 模块代码、训练/评测入口、
> 九模块后端能力目录和前端证据工作台。当前只有自动化与 Fake Worker 闭环；R0 数据许可、事件
> 隔离审批、真实 head checkpoint、灾害 LoRA、Real Worker E2E 和资源测量均未完成，不得报告
> 真实精度或称九模块全部生产就绪。

> 本机固定样本测评主要证明部署兼容性；除变化检测的 1,333 条本机 val 复测外，不得将其
> 冒充队长本机官方完整 val。训练机完整 val、筛选指标、本机部署验收和最终比赛指标必须
> 分开记录。

> **设计理念**：先用目标值训练并评测，若精度不达预期，在不超过上限的前提下升级模型/增加参数。
> 
> **基础 MLLM 选型**：
> - 🥇 首选：**Qwen2-VL-2B**（2.1B, INT4 ~1.5GB）
> - 🥈 备选：**InternVL3.5-2B**（2.2B，仅多 0.1B，综合 benchmark 更强）
> - 👀 观察：**TinyRS-R1**（专为 RS 设计的 2B 模型，待确认权重公开）
> - ❌ 暂不推荐：Qwen3-VL-2B（实际 ~2.8B，超上限）
> - 升级路径：Qwen2-VL-2B → InternVL3.5-2B →（必要时）Qwen3-VL-4B

---

## 2. 项目目录结构

```
StarVision/
├── CLAUDE.md                     # ← 本文件（项目治理）
├── README.md                     # 项目说明
├── 约束文档.md                    # ← 索引页，指向 docs/ 下各规范文档
├── 系统的模块化架构.md             # ← 架构设计文档（模块详细设计已拆分至 docs/modules/）
├── 模块开发模板.md                 # ← 新模块开发模板（含 Agent prompt）
├── 系统资源估算与可行性分析.md       # 资源估算与约束合规
├── .gitignore
├── .gitattributes                # Git LFS 配置
├── requirements.txt
│
├── backend/                      # 🌐 Web 后端（队长/队员A负责）
│   ├── api/                      # FastAPI 路由、Schema 与应用入口
│   ├── application/              # Session、资源与任务用例
│   ├── domain/                   # 领域模型、错误与九模块能力目录
│   ├── infrastructure/           # SQLite WAL 持久化
│   ├── worker/                   # Fake/Real Worker 与执行适配器
│   ├── tests/                    # 后端行为、契约与安全测试
│   └── openapi-v1.json           # 前后端版本化接口契约
│
├── frontend/                     # 🖥️ React + TypeScript Web 工作台
│   ├── src/                      # 页面、组件、API/SSE 客户端和结果映射
│   ├── public/                   # 前端静态素材
│   ├── README.md                 # 前端能力与开发入口
│   └── 联调指南.md                # 前后端启动、认证和九模块联调
│
├── docs/                         # 📚 项目文档（按需加载，减少 Agent token 消耗）
│   ├── README.md                 # 文档总索引与当前/历史证据导航
│   ├── interface-spec.md         # BaseModule 接口规范（全员必读）
│   ├── coding-standards.md       # 编码规范 + Git 约定
│   ├── compliance-checklist.md   # 提交前自检清单
│   ├── training-guide.md         # 8-bit QLoRA 训练完整指南
│   ├── training-execution/       # 六套已完成训练轮次的冻结归档（覆盖七个模块）
│   ├── git-management.md         # Git 仓库管理约束（分支/提交/AI Agent 规则）
│   ├── training-results/         # 八模块训练结果和轮次口径
│   ├── first-round-evaluation/   # 第一轮固定样本与验收证据
│   ├── second-round-evaluation/  # 第二轮候选、审批、样例和替换验收
│   ├── second-round-improvement/ # 第二轮历史设计依据
│   ├── archive/                  # 已执行或被新结论替代的历史计划
│   ├── 基础MLLM选型与教师模型研究报告.html
│   ├── 知识蒸馏在系统中的应用.html
│   ├── schemas/                  # 各模块 JSON Schema（每人看自己的）
│   │   ├── change-detection.md
│   │   ├── change-captioning.md
│   │   ├── image-captioning.md
│   │   ├── visual-qa.md
│   │   ├── visual-grounding.md
│   │   ├── object-counting.md
│   │   ├── scene-classification.md
│   │   ├── semantic-segmentation.md
│   │   └── disaster-assessment.md
│   └── modules/                  # 各模块详细设计（每人看自己的）
│       ├── change-detection.md
│       ├── change-captioning.md
│       ├── image-captioning.md
│       ├── visual-qa.md
│       ├── visual-grounding.md
│       ├── object-counting.md
│       ├── scene-classification.md
│       ├── semantic-segmentation.md
│       └── disaster-assessment.md
│
├── members/                      # 👥 队员定制化文档
│   ├── 队员B/
│   ├── 队员C/
│   └── 队员D/
│
├── models/                       # 📦 基座模型获取说明（权重不在此处）
│   └── README.md
│
├── orchestrator/                 # 🧠 调度中心（队员A 负责）
│   ├── src/
│   │   ├── __init__.py
│   │   ├── agent.py
│   │   ├── tool_registry.py
│   │   └── lazy_loader.py
│   ├── prompts/
│   ├── configs/
│   └── tests/
│
├── modules/                      # 🧩 任务模块
│   ├── base_module.py            # ⚠️ 模块基类，所有模块必须继承
│   ├── __init__.py               # 模块注册入口
│   │
│   ├── change_detection/         # 变化检测模块（队员B）
│   ├── change_captioning/        # 变化描述模块（队员B）
│   ├── image_captioning/         # 图像描述模块（队员C）
│   ├── visual_qa/                # 视觉问答模块（队员C）
│   ├── visual_grounding/         # 视觉定位模块（队员D）
│   ├── object_counting/          # 目标计数模块（队员D）
│   ├── scene_classification/     # 场景分类模块
│   ├── semantic_segmentation/    # 语义分割模块
│   └── disaster_assessment/      # 双时相灾害检测与评估模块
│
├── shared/                       # 🔗 共享组件
│   ├── __init__.py
│   ├── vision_encoder.py
│   ├── eo_encoder.py             # 场景分类/语义分割共享轻量编码器
│   ├── data_utils.py
│   └── metrics/
│
├── configs/
│   └── default.yaml
│
├── scripts/
│   ├── run.py                    # 统一推理入口
│   ├── module_dispatch.py        # 模块脚本分发器
│   ├── evaluate.py               # 统一评测入口
│   └── train_module.py           # 统一训练入口
│
├── tests/                        # 集成测试
└── datasets/                     # 数据集（.gitignore 排除，不入仓库）
```

---

## 3. 模块接口规范（强制）

### 3.1 BaseModule 基类

文件位置：`modules/base_module.py`

每个模块必须是一个继承 `BaseModule` 的类，实现以下方法：

```python
class BaseModule(ABC):
    # ── 必须定义的类属性 ──
    module_name: str           # 唯一标识符，如 "change_detection"
    description: str           # 一句话功能描述
    version: str               # 语义化版本 "0.1.0"
    input_schema: Dict         # 输入 JSON Schema
    output_schema: Dict        # 输出 JSON Schema
    supported_datasets: List   # 训练该模块的数据集列表
    weight_files: Dict         # 权重文件映射

    # ── 必须实现的抽象方法 ──
    def _load_model(self): ...         # 加载模型权重
    def preprocess(self, inputs): ...  # 输入预处理
    def infer(self, processed): ...    # 核心推理
    def postprocess(self, raw, inputs): ... # 输出后处理

    # ── 统一调用入口（不应覆写）──
    def __call__(self, inputs) -> Dict:  # 统一调用 + 计时 + 异常处理
```

### 3.2 模块统一输出格式

所有模块的 `__call__` 返回的 Dict 必须包含以下字段：

```python
{
    "status": "success" | "error",   # 必填
    "module": str,                    # 必填，模块名
    "module_version": str,            # 必填
    "inference_time_ms": float,       # 必填
    # ... 模块特有字段 ...
}
```

### 3.3 调度执行契约

- 每个计划任务必须有唯一 `task_id`；依赖项使用 `depends_on` 引用任务 ID，不能用模块名代替任务身份。
- 同一模块可在一个计划中调用多次，结果按 `task_id` 隔离。
- 跨任务数据只能通过 `input_bindings` 映射到目标模块 `input_schema` 已声明字段。
- 禁止向模块输入注入 `_change_detection_result`、`_xxx_result` 等 Schema 外字段。
- 前置任务失败时，下游依赖任务标记为 `skipped`，不得继续使用缺失结果。
- 详细执行状态由 `ExecutionContext` 记录；模块返回 `status="error"` 视为任务失败。

实现与测试以 `orchestrator/src/execution.py` 和
`orchestrator/tests/test_execution_contract.py` 为准。

### 3.4 注册、配置与统一入口

- 动态注册类名固定为：`ChangeDetectionModule`、`ChangeCaptioningModule`、
  `ImageCaptioningModule`、`VisualQAModule`、`VisualGroundingModule`、
  `ObjectCountingModule`、`SceneClassificationModule`、
  `SemanticSegmentationModule`。
- 模块不得覆写 `BaseModule.__call__`。
- 配置优先级为：默认 `configs/default.yaml` < 自定义 YAML < 环境变量
  `STARVISION__...` < CLI `--set`。
- 模块训练和评测脚本必须提供 `main(argv=None) -> int`，并支持 `--dry-run`。
- 统一入口是 `scripts/run.py`、`scripts/train_module.py` 和
  `scripts/evaluate.py`；不得另建绕过配置加载器的团队级入口。
- `change_captioning`、`image_captioning`、`visual_qa` 和 `disaster_assessment` 必须通过
  `shared.mllm_runtime.get_shared_mllm_handle()` 获取基座和 LoRA adapter，
  不得在模块内再次调用 `Qwen2VLForConditionalGeneration.from_pretrained()`。
- 模块合并前运行 `scripts/accept_module.py`；真实权重或测试替身可用时再增加
  `--smoke` 样例验收。
- 模块 mock 必须由显式 `mock_mode=true` 启用。生产模式缺少权重或 adapter 时必须失败，
  不得静默回退到裸基座、随机模型或伪造结果。
- mock 模型只用于验证实例化、注册、预处理、推理、后处理和 Schema 闭环；输出必须
  确定、CPU 可运行且符合 Schema，不用于报告精度。
- 训练产物交付后必须在 `docs/training-results/` 记录训练摘要、指标、权重落位状态和
  真实验收状态。mock smoke 成功不得作为生产可用结论。
- 所有任务模块均必须以当前训练结果、受控候选、默认路径和真实验收证据作为生产结论依据；
  已完成某一训练轮次不等于最终比赛达标。指标不理想或最终资源测量未闭环的模块仍需继续改进。
- 蒸馏模块必须保留 teacher 使用记录和 baseline 对比。如果蒸馏结果低于监督基线，应优先采用
  验证集上更优的权重，并记录蒸馏失败原因。

异常时：
```python
{
    "status": "error",
    "module": str,
    "module_version": str,
    "error": str,                     # 错误描述
    "error_type": str,                # 异常类名
    "inference_time_ms": float,
}
```

---

## 4. Agent 使用规则

### 4.1 各队员的 Agent 工作边界

```
队员A/队长的 Agent（后端 + 调度中心 + 系统集成）:
  ✅ 可以修改: backend/**, orchestrator/**, shared/**, configs/**, tests/test_integration.py
  ❌ 不得修改: modules/change_detection/**, modules/image_captioning/**, ...
  📖 只读参考: modules/base_module.py（基类定义）

队员B 的 Agent（变化检测 + 变化描述）:
  ✅ 可以修改: modules/change_detection/**, modules/change_captioning/**
  ❌ 不得修改: orchestrator/**, modules/image_captioning/**, ...
  📖 只读参考: modules/base_module.py

队员C 的 Agent（图像描述 + VQA）:
  ✅ 可以修改: modules/image_captioning/**, modules/visual_qa/**
  ❌ 不得修改: orchestrator/**, modules/change_detection/**, ...
  📖 只读参考: modules/base_module.py

队员D 的 Agent（视觉定位 + 目标计数）:
  ✅ 可以修改: modules/visual_grounding/**, modules/object_counting/**
  ❌ 不得修改: orchestrator/**, modules/change_detection/**, ...
  📖 只读参考: modules/base_module.py
```

### 4.2 Agent 指令模板

每个队员启动 Agent 时，应该在 prompt 中包含以下信息：

```
【项目背景】
星瀚智算系统，MLLM调度+独立任务模块的多模态遥感解译系统。
请先阅读 CLAUDE.md 和 约束文档.md。

【我的职责】
我负责 modules/<module_name>/ 模块。
我的模块要实现 <功能描述>，训练数据来自 <数据集名称>。

【关键约束】
1. 必须继承 modules/base_module.py 中的 BaseModule
2. 输入/输出必须严格遵守 docs/schemas/ 中对应模块的 JSON Schema
3. 不得修改 orchestrator/ 和其他 modules/ 目录下的文件
4. 模型权重文件放 modules/<module>/weights/ 作为本机/发布候选；普通 Git 不提交权重，最终发布方式由队长决定
5. 单元测试放 modules/<module>/tests/
6. Git 操作严格遵守 docs/git-management.md（禁止push main、禁止force push等）

【当前任务】
<具体任务描述>
```

---

## 5. 数据集使用规则

| 数据集 | 用于训练 | 用于评测 | 优先级 |
|--------|---------|---------|--------|
| VRSBench | 图像描述、VQA、视觉定位 | 同左 + CHAIR | ⭐⭐⭐ 最高 |
| LEVIR-MCI | 变化检测、变化描述 | 同左（MIoU, BLEU, CIDEr）| ⭐⭐⭐ 最高 |
| MME-RealWorld RS | VQA、目标计数 | 同左（多选Accuracy）| ⭐⭐ 中等 |
| XLRS-Bench | ⚠️ 不建议用于训练 | 16维能力压力测试 | ⭐ 仅评测 |

---

## 6. Git 工作流

```
main 分支（稳定版本，始终可运行）
  ├── feat/change-detection    ← 队员B
  ├── feat/image-captioning    ← 队员C
  ├── feat/visual-grounding    ← 队员D
  └── feat/<module-name>       ← 通用格式

规则:
  - 不要在 main 上直接提交
  - feature 分支命名：feat/<模块名>
  - 提交信息格式：<type>(<scope>): <description>
    例: feat(change_detection): implement TinyCD model
    例: fix(base_module): correct output schema validation
  - 合并前需至少 1 人 Code Review
```

---

## 7. 关键参考文件

| 文件 | 内容 | 谁需要读 |
|------|------|---------|
| `CLAUDE.md` | 本文件（项目治理入口） | 全员 |
| `约束文档.md` | 文档索引 + 约束总则 | 全员（从此出发按需跳转） |
| `系统的模块化架构.md` | 系统架构、数据流、设计原理 | 全员 |
| `系统资源估算与可行性分析.md` | 参数/显存/训练资源估算 | 全员参考 |
| `模块开发模板.md` | 新模块开发模板（含 Agent prompt） | 队员B/C/D |
| `backend/README.md` | 后端安装、API/Worker 启动、配置与测试 | 队长/前端联调成员 |
| `backend/openapi-v1.json` | 前后端版本化 API 契约快照 | 前后端开发成员 |
| `frontend/README.md` | 前端能力、启动、目录和验证入口 | 前端与系统集成人员 |
| `frontend/联调指南.md` | API、Worker、认证、九模块联调与验收边界 | 队长/前端联调成员 |
| `docs/interface-spec.md` | BaseModule 完整源码 + 验证脚本 | 全员（队员B/C/D必须继承） |
| `docs/coding-standards.md` | 命名规范、代码风格、测试规范、Git 规范 | 全员 |
| `docs/compliance-checklist.md` | 提交前自检清单 | 全员（提PR前必读） |
| `docs/training-guide.md` | 8-bit QLoRA 训练完整指南（环境/代码/调试） | 队员B/C/D（训练时必读） |
| `docs/README.md` | 当前结论、规范、训练和历史资料总索引 | 全员 |
| `docs/training-results/` | 八模块训练结果和轮次口径 | 队长/全员集成时参考 |
| `docs/second-round-evaluation/` | 第二轮候选、审批、部署样例和默认路径验收 | 队长/模块负责人 |
| `docs/git-management.md` | Git 仓库管理约束（分支/提交/AI Agent 规则） | 全员（开发前必读） |
| `docs/基础MLLM选型与教师模型研究报告.html` | MLLM 选型对比 + 教师模型调研 | 全员参考 |
| `docs/知识蒸馏在系统中的应用.html` | 蒸馏流程 + 全模块策略 | 全员参考 |
| `docs/schemas/<module>.md` | 各模块 JSON Schema（9个独立文件） | 按模块分工查阅 |
| `docs/modules/<module>.md` | 各模块详细设计（9个独立文件） | 按模块分工查阅 |
| `members/<队员>/README.md` | 队员专属开发指南 | 按角色查阅 |
| `modules/base_module.py` | BaseModule 基类源码 | 全员（队员B/C/D需要继承） |

---

## 8. 快速启动（新队员入职）

```bash
# 1. 克隆仓库
git clone <repo-url>
cd StarVision

# 1.1 配置 Git（避免中文文件名在终端显示为乱码）
git config core.quotepath false

# 2. 安装依赖
python -m pip install -r requirements.txt
python -m pip install -r backend/requirements.txt

# 3. 验证系统
python -c "from modules.base_module import BaseModule; print('OK')"

# 4. 阅读文档（按角色）
#    全员: CLAUDE.md → README.md → docs/README.md → 约束文档.md
#          → docs/interface-spec.md → docs/git-management.md
#    队员B: docs/schemas/change-detection.md, docs/schemas/change-captioning.md
#           docs/modules/change-detection.md, docs/modules/change-captioning.md
#    队员C: docs/schemas/image-captioning.md, docs/schemas/visual-qa.md
#           docs/modules/image-captioning.md, docs/modules/visual-qa.md
#    队员D: docs/schemas/visual-grounding.md, docs/schemas/object-counting.md
#           docs/modules/visual-grounding.md, docs/modules/object-counting.md
#           复现旧轮次还必须阅读 docs/training-execution/README.md 和对应冻结归档

# 5. 阅读训练指南
#    MLLM/LoRA 训练前必读: docs/training-guide.md（8-bit QLoRA 训练完整指南）
#    旧轮次复现: docs/training-execution/README.md 和对应冻结归档
#    当前代码新训练: 创建新的版本化执行包，不修改旧包身份

# 6. 运行测试
python -m pytest backend/tests orchestrator/tests tests -q --import-mode=importlib

# 7. 开始开发
# 确定自己负责的模块 → 阅读 docs/schemas/ 中对应 Schema
#   → 阅读 docs/training-guide.md → 复制 模块开发模板 开始
```
