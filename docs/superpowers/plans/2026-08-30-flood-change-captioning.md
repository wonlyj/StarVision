# Flood Change Captioning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不修改中央注册、其他模块或共享代码的前提下，实现可审计、可恢复、只描述有水体特异证据的独立洪灾双时相变化描述模块。

**Architecture:** 生产推理通过共享 Qwen2-VL 运行时取得唯一基座，先由 `FloodTemporalAdapter` 与 `FloodEvidenceHead` 生成结构化证据和内部干扰信号，再由冻结 dev 阈值决定双路径：有水体特异证据时使用唯一洪灾 LoRA 生成自然描述；无水体特异证据时返回确定性保守句。离线训练在独立进程中只加载一份可训练 Qwen 基座，完成 evidence 搜索、17/42/73 seed 选择和唯一一次 LoRA 训练。

**Tech Stack:** Python 3、PyTorch、Transformers/Qwen2-VL、PEFT/QLoRA、Pillow、PyYAML、jsonschema、pytest。

---

## 0. 治理与执行边界

- 当前实施分支必须始终为 `codex/flood-change-captioning`；不得合并到 `main`、不得创建独立 worktree、不得推送远端。
- 实施代码只能位于 `modules/flood_change_captioning/**`；文档只能新增或修改本模块直接对应的设计、实施和训练执行文档。
- 不修改 `modules/__init__.py`，也不创建或修改任何 `modules/**/__init__.py`。新模块使用 Python namespace 子包路径，并在测试中从 `modules.flood_change_captioning.src.module` 直接导入。
- `orchestrator/src/tool_registry.py`、`shared/**`、其他 `modules/**`、`configs/**`、前后端以及旧冻结训练包全部只读。
- 本计划获批仅授权进入实现；本地 commit、执行真实训练、生成冻结执行包或推送仍需用户分别明确批准。计划中的提交点只是未来检查点，不自动授权执行。
- 任何阶段都不得读取 test 来选择容量、学习率、seed、阈值、prompt 或 checkpoint。

## 1. 逐文件职责图

### 1.1 模块实现文件

| 文件 | 职责 |
| --- | --- |
| `modules/flood_change_captioning/README.md` | 模块能力、输入输出、双路径门禁、权重布局、CLI 与限制说明 |
| `modules/flood_change_captioning/configs/default.yaml` | 生产推理默认项、共享基座标识、evidence/LoRA 路径、冻结门限、生成参数 |
| `modules/flood_change_captioning/configs/training.yaml` | R0-R5 搜索空间、seed、资源上限、resume 合同、gold/pred evidence 混合比例 |
| `modules/flood_change_captioning/configs/eval.yaml` | R6 指标、分来源汇总、有效标签规则、安全与多样性验收阈值 |
| `modules/flood_change_captioning/src/contracts.py` | Draft-07 输入/输出 Schema、公开枚举、保守句、模型身份字段 |
| `modules/flood_change_captioning/src/caption_audit.py` | caption 非空/语言/风险审计；隔离危险、建设、伪变化和非水体文本，不做模板改写 |
| `modules/flood_change_captioning/src/dedup.py` | 图像/caption 哈希、精确重复和近重复聚类、跨 split 泄漏检查 |
| `modules/flood_change_captioning/src/dataset.py` | RSCC-EBD/xBD 匹配、scene/part 分组、manifest 生成、`EBD/`/`xBD/` 逻辑相对路径与 split 冻结 |
| `modules/flood_change_captioning/src/evidence_labels.py` | 从合格 caption 抽取三态弱标签和 loss mask；生成可机械复核的 hard-negative 门禁标签 |
| `modules/flood_change_captioning/src/model.py` | `FloodTemporalAdapter`、`FloodEvidenceHead`、checkpoint 加载与参数预算 |
| `modules/flood_change_captioning/src/gating.py` | 冻结阈值、冲突消解、`flood_specific` 判定、warning 映射和公开证据清洗 |
| `modules/flood_change_captioning/src/prompts.py` | 双图 chat 内容、结构化 evidence 注入、完整判别规则、一次最小纠错提示 |
| `modules/flood_change_captioning/src/runtime.py` | 共享视觉特征调用、LoRA 会话、双图预处理、英文生成与受控中文翻译 |
| `modules/flood_change_captioning/src/module.py` | `FloodChangeCaptioningModule(BaseModule)`；校验、门禁、生成、后验校验；不覆写 `__call__` |
| `modules/flood_change_captioning/src/run_state.py` | 内容寻址、阶段完成标记、哈希验证、合法产物复用和原子写入 |
| `modules/flood_change_captioning/src/training.py` | evidence 与唯一 LoRA 的训练入口、masked loss、gold/pred evidence 混合和 checkpoint 摘要 |
| `modules/flood_change_captioning/src/metrics.py` | caption、证据、门禁、安全、多样性、资源和 source-balanced 指标 |
| `modules/flood_change_captioning/scripts/prepare_data.py` | R0 数据审计、匹配、隔离、去重、划分与冻结 manifest CLI |
| `modules/flood_change_captioning/scripts/train.py` | R1/R2/R3/R5 单候选训练 CLI；拒绝未选 seed 的 LoRA 训练 |
| `modules/flood_change_captioning/scripts/select_candidate.py` | R1/R2/R3 dev 产物的确定性 R4 选择；只读候选，不触发训练 |
| `modules/flood_change_captioning/scripts/evaluate.py` | dev 或冻结 test 评测 CLI；test 身份不符立即失败 |
| `modules/flood_change_captioning/scripts/run_pipeline.py` | R0-R6 编排、断点恢复、只运行缺失阶段、保证 R5 仅一次 |
| `modules/flood_change_captioning/scripts/package_training.py` | runner 全路径通过后生成新训练执行包清单与 SHA256；提供 `main(argv=None)`/`--dry-run`，不触碰旧执行包 |
| `modules/flood_change_captioning/weights/.gitkeep` | 保留权重目录；不提交训练权重 |
| `modules/flood_change_captioning/outputs/.gitkeep` | 保留运行输出目录；不提交本地产物 |

### 1.2 测试与 fixture 文件

| 文件 | 主要覆盖 |
| --- | --- |
| `modules/flood_change_captioning/tests/test_contracts.py` | Draft-07、success/error 条件、组合约束和新增 warning |
| `modules/flood_change_captioning/tests/test_caption_audit.py` | null 防护、原文保留、危险文本隔离、建设/伪变化隔离 |
| `modules/flood_change_captioning/tests/test_dataset.py` | EBD/xBD 匹配、caption 不丢失、来源统计、scene/part 同组 |
| `modules/flood_change_captioning/tests/test_dedup.py` | 精确/近重复聚类不跨 split、确定性簇 ID |
| `modules/flood_change_captioning/tests/test_evidence_labels.py` | 三态标签、unknown mask、直接损坏与遮挡区分、hard negative 合法性 |
| `modules/flood_change_captioning/tests/test_model.py` | tensor shape、参数预算、head 输出组、共享视觉 token 输入 |
| `modules/flood_change_captioning/tests/test_gating.py` | 水体特异门禁、warning 非否决、纯建设/伪变化保守路径 |
| `modules/flood_change_captioning/tests/test_prompts.py` | 两个 image item、完整 Prompt 判别规则、无建设公开内容 |
| `modules/flood_change_captioning/tests/test_module.py` | BaseModule、共享运行时、缺权重失败、双路径、中英文、ToolRegistry 直注册 |
| `modules/flood_change_captioning/tests/test_training.py` | masked loss、候选恢复、单基座、gold/pred 混合、唯一 LoRA 约束 |
| `modules/flood_change_captioning/tests/test_selector.py` | 选择排序、三 seed、失败后只重跑 selector、真实目录布局 |
| `modules/flood_change_captioning/tests/test_metrics.py` | active-label macro-F1、门禁、安全、多样性与分来源汇总 |
| `modules/flood_change_captioning/tests/test_scripts.py` | 所有 CLI 的 `main(argv=None) -> int`、`--dry-run`、错误码 |
| `modules/flood_change_captioning/tests/test_pipeline.py` | R0-R6 端到端 fixture、resume、R5 只启动一次、冻结前门禁 |
| `modules/flood_change_captioning/tests/fixtures/*` | 小型双图、RSCC JSONL、xBD part、重复簇、危险 caption 和阶段产物 |

### 1.3 新训练执行文档（只能在 runner 测试全部通过后生成）

| 文件 | 职责 |
| --- | --- |
| `docs/training-execution/flood-change-captioning/README.md` | 环境、R0-R6 顺序、恢复方式、验收与失败处理 |
| `docs/training-execution/flood-change-captioning/agent-prompt.md` | 训练代理的只读输入、禁止操作和停止条件 |
| `docs/training-execution/flood-change-captioning/run_training.ps1` | 调用已测试 `run_pipeline.py` 的薄封装，不复制训练逻辑 |
| `docs/training-execution/flood-change-captioning/immutable-manifest.json` | 分支/提交、配置、数据身份、命令、预期产物合同 |
| `docs/training-execution/flood-change-captioning/SHA256SUMS` | 上述新执行包文件校验和；不包含人工签署文件 |

## 2. 训练阶段、输入与冻结产物

| 阶段 | 允许读取 | 选择行为 | 必需产物 |
| --- | --- | --- | --- |
| R0 数据审计 | RSCC_qvq、EBD Pakistan、xBD Midwest 原始只读数据 | 冻结匹配规则、隔离规则和 train/dev/test；不看 test 内容选规则 | `r0/manifest.jsonl`、`accepted.jsonl`、`quarantine.jsonl`、`split-summary.json`、`duplicate-clusters.json`、`dataset-identity.json`、`zero-shot-dev.json` |
| R1 容量搜索 | train + dev | seed 42，hidden 128/192/256，按 dev 自动选容量 | 每候选 checkpoint、`training_summary.json`、`dev_metrics.json`，以及 `r1/selection.json` |
| R2 学习率搜索 | train + dev | seed 42，5e-5/1e-4/2e-4，按 dev 自动选学习率 | 每候选同上，以及 `r2/selection.json` |
| R3 三 seed head | train + dev | 固定容量/lr，训练 17/42/73 | `r3/seed-{17,42,73}/evidence_head.safetensors` 与摘要 |
| R4 自动选择 | 只读 R3 dev 产物 | source-balanced evidence macro-F1 → spatial F1 → 冲突率 → 参数量 → seed | `r4/selected_head.json`；selector 失败只重跑本阶段 |
| R5 唯一 LoRA | train + dev + R4 选择 | 仅 selected head seed；rank 32 attention-only；只启动一个 run | `r5/final_lora/adapter_model.safetensors`、adapter/processor 配置、`training_summary.json`、`best-checkpoint.json` |
| R6 冻结测试 | frozen test + 已冻结阈值/prompt/head/LoRA | 不做任何选择 | `r6/predictions.jsonl`、`metrics.json`、`safety.json`、`diversity.json`、`resources.json`、`release-decision.json` |

所有目录包含 `stage_identity.json` 和 `COMPLETE.json`。复用条件是输入哈希、配置哈希、代码身份、候选身份和必需文件哈希全部匹配；任何一项不匹配都不得伪装为可恢复产物。

## 3. 实施任务

### Task 1: 建立合同、配置与 namespace 模块骨架

**Files:** 创建 README、三个 YAML、`src/contracts.py`、权重/输出占位文件；测试 `test_contracts.py`。不创建任何 `__init__.py`。

- [ ] 写失败测试：Draft-07 Schema 合法，`flood_specific` 和 `visible_structural_damage_objects` 必填，四个新增 warning 可用，`additionalProperties=false`。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_contracts.py -q`，预期因模块不存在而失败。
- [ ] 实现公开常量和 Schema；保守句固定为：

```python
NO_CLEAR_FLOOD_CAPTIONS = {
    "en": "No clear flood-related change is visible.",
    "zh": "未观察到明确的洪灾相关变化。",
}
```

- [ ] 配置中显式分离 `mock_mode`、共享基座、evidence checkpoint、LoRA adapter 与冻结 threshold 路径；生产默认 `mock_mode: false`。
- [ ] 重跑测试并执行 `python -m pytest modules/flood_change_captioning/tests/test_contracts.py -q`，预期通过。

### Task 2: caption 审计、弱标签和 hard-negative 合同

**Files:** 创建 `src/caption_audit.py`、`src/evidence_labels.py`、对应测试和小型 JSONL fixture。

- [ ] 写失败测试，覆盖：合格英文原样保留；null/空白、伤亡、建设/拆除、云影/季节/配准误判整条隔离；等级、经济损失、确定因果和永久毁坏可原样保留；不得输出替代模板。
- [ ] 写三态标签测试：caption 未提及标签必须得到 `unknown` 且 loss mask 为 0，不能当 negative。
- [ ] 写对象消失与直接损坏测试：`not visible` 只能映射到遮挡；只有直接损坏措辞且通过风险规则才映射可见结构损坏。
- [ ] 实现版本化审计结果：

```python
@dataclass(frozen=True)
class CaptionAuditResult:
    accepted: bool
    original_caption: str | None
    reasons: tuple[str, ...]
    hard_negative_kind: str | None
```

- [ ] 规定 quarantined 文本永不进入 LoRA target/prompt；仅机械可复核的纯建设或伪变化图像对可提供 gate hard negative。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_caption_audit.py modules/flood_change_captioning/tests/test_evidence_labels.py -q`，预期通过。

### Task 3: R0 匹配、去重、分组与冻结划分

**Files:** 创建 `src/dataset.py`、`src/dedup.py`、`scripts/prepare_data.py`、对应测试与 EBD/xBD fixture。

- [ ] 写失败测试，证明 `RSCC_qvq.jsonl.change_caption` 有值时 manifest 不得为 null，并拒绝从 xBD 标签 JSON 取 caption。
- [ ] 写 xBD scene 归一化测试，`part1` 至 `part4` 必须共享 `scene_group_id` 并进入同一 split。
- [ ] 写图像 SHA256、caption 精确重复和感知近重复簇不跨 split 测试；聚类结果必须与输入顺序无关。
- [ ] 实现 `ManifestRecord`、标准化 stem 匹配、相对 `DATA_ROOT` 路径、来源/事件/官方 split 追踪。
- [ ] 实现先分组聚类、后切分；EBD scene 80/10/10，xBD 优先 train/tier3/hold-test，只有官方身份不可用时才走版本化 fallback。
- [ ] `prepare_data.main(argv=None) -> int` 支持 `--dry-run`；dry-run 只打印计划和输入检查，不读取全量图像、不写输出。
- [ ] 生成 R0 分来源统计和冻结 identity；若 train < 2000、EBD train < 300、xBD train < 150、EBD dev/test < 100 或 xBD dev/test < 50，返回 2 并停止。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_dataset.py modules/flood_change_captioning/tests/test_dedup.py modules/flood_change_captioning/tests/test_scripts.py -q`，预期通过。

### Task 4: FloodTemporalAdapter 与 FloodEvidenceHead

**Files:** 创建 `src/model.py`、`tests/test_model.py`。

- [ ] 写失败测试：输入 `V1/V2/grid` 后输出水体、对象、方向、范围、遮挡、直接可见损坏和内部 nuisance logits；空间维度与 Qwen grid 对齐。
- [ ] 写参数预算测试：temporal adapter 增量参数不超过 10M；head 候选 hidden_dim 仅允许 128/192/256。
- [ ] 实现共享投影、有符号差分、绝对差分、双向 cross-attention、global query 与多任务 heads；不得实例化第二视觉骨干。
- [ ] 实现 masked multi-task loss，`unknown` 位置严格不参与梯度；门禁 hard negative 只监督允许的内部/水体特异字段。
- [ ] 实现 evidence checkpoint 身份，包括基座 ID、hidden/lr/seed、label extractor 版本和参数 SHA256。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_model.py -q`，预期通过。

### Task 5: 水体门禁、Prompt 与安全后验

**Files:** 创建 `src/gating.py`、`src/prompts.py`、`tests/test_gating.py`、`tests/test_prompts.py`。

- [ ] 写门禁矩阵测试：纯建设、二值变化、云影、季节/光照、全局色差、misalignment 均为 false；连续新水面、水体边界扩张、道路/农田受淹、对象被水包围为 true。
- [ ] 写混合场景测试：建设+nuisance+可靠水体证据仍为 true，公开 evidence 不含建设，warnings 保留。
- [ ] 写 warning 非否决测试：任何单一 warning 或多个 warning 都不能在水体证据仍过阈值时把 gate 改为 false。
- [ ] 实现 dev 冻结阈值加载和冲突规则；生产缺 threshold 文件明确失败。
- [ ] Prompt 测试以必要语义片段为断言，不锁死全部字符串；必须包含二值变化非证明、建设不描述、伪变化排除、水体特异条件、遮挡非毁坏和禁止结论。
- [ ] 实现后验扫描，拒绝建设、伤亡、精确面积，以及由遮挡或伪变化单独导出的结论；允许用户授权的等级、损失、因果和永久毁坏；正路径最多纠错一次。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_gating.py modules/flood_change_captioning/tests/test_prompts.py -q`，预期通过。

### Task 6: 生产模块与共享 Qwen 运行时适配

**Files:** 创建 `src/runtime.py`、`src/module.py`、`tests/test_module.py` 与 PPM fixture。

- [ ] 写失败测试：类名和 `module_name` 正确、继承 `BaseModule`、类字典中没有 `__call__`、Schema 外字段被拒绝。
- [ ] 写生产测试：必须调用 `shared.mllm_runtime.get_shared_mllm_handle(...)`；不得出现 `from_pretrained`；缺 head/LoRA/threshold 明确返回 error，不能静默 mock。
- [ ] 写双图 chat 测试：processor 收到两个 image content item；生成只解码新增 token；tensor 移到共享 handle 的实际设备。
- [ ] 写双路径测试：gate false 不调用 LoRA，返回精确保守句；gate true 调用唯一 LoRA 并保留自然洪灾细节。
- [ ] 写中英文测试：LoRA 原生只生成英文；中文由共享基座受控翻译，翻译前后 evidence 与禁止事实不变。
- [ ] 直接实例化 `ToolRegistry` 并 `register(module)`，验证 capability、Schema 与调用；不改中央 `MODULE_SPECS`。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_module.py -q`，预期通过。

### Task 7: 可恢复训练状态与 evidence 搜索

**Files:** 创建 `src/run_state.py`、`src/training.py`、`scripts/train.py`、`tests/test_training.py`。

- [ ] 写内容寻址测试：只有输入/config/code/candidate/产物哈希全匹配且 `COMPLETE.json` 完整时才复用。
- [ ] 写损坏/部分候选测试：不完整候选不能当完成；只重跑该候选，不能删除或重跑其他合法候选。
- [ ] 写单基座训练测试：每个训练进程只调用一次 base loader；训练代码不通过推理共享 handle 反向传播。
- [ ] 实现 `train.py --stage {capacity,learning_rate,final_head,lora} --dry-run`，所有分支 `main(argv=None) -> int`。
- [ ] 实现 R1/R2/R3 masked evidence 训练，保存 checkpoint、dev metrics、训练摘要、资源与身份。
- [ ] 实现 R5 保护：必须提供合法 `r4/selected_head.json`，seed 必须一致，目标目录中已有合法 final LoRA 时复用，任何第二 seed 请求返回 2。
- [ ] LoRA 使用 rank 32 attention-only；训练 batch 按冻结配置混合 50% gold 弱标签 evidence 与 50% selected-head 预测 evidence，unknown 字段不伪造事实。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_training.py -q`，预期通过。

### Task 8: 确定性 selector 与唯一 LoRA 绑定

**Files:** 创建 `scripts/select_candidate.py`、`tests/test_selector.py`。

- [ ] 用真实 runner 布局建立三个候选 fixture；缺 summary、metrics、checkpoint 或 identity 的候选必须拒绝。
- [ ] 实现排序：source-balanced evidence macro-F1 降序、spatial macro-F1 降序、forbidden/conflict rate 升序、参数量升序、seed/candidate ID 升序。
- [ ] selector 只读候选并原子写 `selection.json`；不得导入或调用训练函数。
- [ ] 写 selector 输出失败测试：重新执行只重写 R4 选择文件，R1-R3 checkpoint mtime/hash 不变。
- [ ] 写部署绑定测试：`selected_head.json` 只允许一个 seed，R5 adapter 路径必须与该 seed 一致。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_selector.py -q`，预期通过。

### Task 9: 指标、评测与 test 隔离

**Files:** 创建 `src/metrics.py`、`scripts/evaluate.py`、`tests/test_metrics.py`。

- [ ] 写 active-label macro-F1 测试：真值和预测均无支持的类别不进入 macro；每类支持数必须输出。
- [ ] 写 gate precision/recall/F1、false-flood-description rate、construction-mention rate、visible-damage F1 和 evidence consistency 测试。
- [ ] 写 BLEU-4/METEOR/ROUGE-L/CIDEr-D、Distinct-1/2、Self-BLEU、精确重复率、最大模板簇和唯一 caption 比例测试。
- [ ] 实现 EBD、xBD、source-balanced 三组汇总；不得只给样本量加权总分。
- [ ] 实现 identity 严格对齐：reference/prediction sample 集合不等、test manifest hash 不符、缺预测或模型身份不完整均返回 2。
- [ ] `evaluate.main(argv=None) -> int` 支持 `--split dev|test` 与 `--dry-run`；test 模式只消费冻结配置，禁止写回阈值/prompt/selector。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_metrics.py modules/flood_change_captioning/tests/test_scripts.py -q`，预期通过。

### Task 10: R0-R6 runner、断点恢复与冻结前 smoke

**Files:** 创建 `scripts/run_pipeline.py`、`tests/test_pipeline.py`。

- [ ] 写 fixture 端到端失败测试，模拟 R0→R6 并记录每个子命令；断言 R1=3 候选、R2=3 候选、R3=3 seed、R4=1 selector、R5=1 LoRA、R6=1 official test。
- [ ] 写恢复测试：完成 R1-R3 后让 R4 首次失败，第二次运行只能重跑 R4 及其后续，已有候选哈希不变。
- [ ] 写冻结门禁测试：任一 CLI 缺 `main(argv=None)`/`--dry-run`、runner 路径错误、fixture smoke 失败或 R5 启动数不为 1 时，package 阶段必须拒绝。
- [ ] 实现 `run_pipeline.main(argv=None) -> int` 和 `--from-stage/--to-stage/--dry-run`；使用 Python 调用明确 argv，不拼接 shell 命令。
- [ ] 运行 `python -m pytest modules/flood_change_captioning/tests/test_pipeline.py -q`，预期通过。

### Task 11: README、训练执行包与全量验收

**Files:** 完成模块 README；创建 `scripts/package_training.py` 与新训练执行文档；测试 `test_scripts.py`、`test_pipeline.py`。

- [ ] README 记录两条生成路径、四类 warnings、模型身份、生产缺权重失败、训练/评测命令和中央注册暂缓。
- [ ] `package_training.py` 先执行/验证全量单元测试、所有 CLI dry-run 和 fixture pipeline smoke 的证据文件，再生成新执行包；不得生成 approval/license 签署门禁。
- [ ] `package_training.main(argv=None) -> int` 支持 `--dry-run`；dry-run 只验证拟打包文件列表和输出位置，不写文件。
- [ ] `run_training.ps1` 只调用模块 runner，不复制 selector 或训练逻辑；路径从执行包位置和显式参数解析，不硬编码个人目录。
- [ ] 生成 SHA256 后再次验证；任何文件变化都使校验失败并要求重新打包。
- [ ] 执行本计划第 4 节全部验收命令；保存输出摘要，但不执行真实训练。

## 4. 实施完成后的验收命令

以下命令在用户批准实施后执行；真实训练和 commit 仍需单独批准。

```powershell
git branch --show-current
git status --short
python -m pytest modules/flood_change_captioning/tests -q
python -m pytest orchestrator/tests tests -q --import-mode=importlib
python -m modules.flood_change_captioning.scripts.prepare_data --dry-run
python -m modules.flood_change_captioning.scripts.train --stage capacity --dry-run
python -m modules.flood_change_captioning.scripts.train --stage learning_rate --dry-run
python -m modules.flood_change_captioning.scripts.train --stage final_head --dry-run
python -m modules.flood_change_captioning.scripts.select_candidate --dry-run
python -m modules.flood_change_captioning.scripts.train --stage lora --dry-run
python -m modules.flood_change_captioning.scripts.evaluate --split dev --dry-run
python -m modules.flood_change_captioning.scripts.evaluate --split test --dry-run
python -m modules.flood_change_captioning.scripts.run_pipeline --dry-run
git diff --check
git diff --name-only
```

预期结果：

- 分支输出严格为 `codex/flood-change-captioning`。
- 两组 pytest 均通过；不得为通过测试而修改只读目录。
- 每个 CLI 返回 0，打印确定性计划，不加载模型、不写训练产物。
- `git diff --check` 无错误。
- `git diff --name-only` 只包含 `modules/flood_change_captioning/**` 和本模块直接对应的新设计、实施、训练执行文档。

## 5. 真实训练前的独立审批门

实现验收通过后仍不自动开始训练。真实 R0 必须先向用户提交以下证据并等待批准：

1. RSCC/EBD/xBD 实际目录和只读性检查；
2. 匹配成功、caption null、隔离原因、EBD/xBD 分来源数量；
3. scene/part 与重复簇泄漏检查；
4. 冻结 train/dev/test identity 和哈希；
5. 预估 GPU、磁盘、时间和唯一基座加载方式；
6. runner fixture smoke 与恢复测试结果；
7. 明确 test 直到 R6 前不参与任何选择。

只有用户明确批准后才运行 R1-R6。R4 失败只重跑 selector；R5 只能为自动选出的唯一 head seed 训练一份 LoRA。

## 6. 当前已解决的设计决定

- 纯建设/拆除：完全不描述，只输出未观察到明确洪灾相关变化。
- 建设与洪水混合：忽略建设，保留有证据的自然洪灾描述。
- warning：表达局限但不单独否决水体特异正路径。
- 对象消失：默认遮挡或难以辨认；只有灾后直接可见结构破坏才描述损坏。
- 固定保守句：仅为 `flood_specific=false` 的推理回退，不是 LoRA 训练目标。
- 水色变化：要求水面内部局部一致证据；全局色偏不得触发。
- 当前没有需要在实现前追加选择的开放设计问题；数据实际可用量和门禁阈值属于 R0/dev 的受控验证项，不由 test 决定。
