# 灾害评估多模态模块详细设计

## 1. 结论与决策

本设计正式采用以下主架构：

> **共享 Qwen 视觉骨干 + 双时相灾害适配器 + 分类/分割证据头 + 灾害 LoRA**

模块名暂定为 `disaster_assessment`，实现类暂定为
`DisasterAssessmentModule`。它是一个独立的遥感多模态模块，不调用
`change_detection`、`semantic_segmentation`、`change_captioning` 或其他任务模块，
但复用进程内唯一的 Qwen 基座、共享视觉编码器和共享 LoRA 运行时。

该方案被选为后续实现的唯一主线，原因如下：

1. 它保留了 StarVision“MLLM 认知基座 + 轻量任务头”的总体方向，不退化成一套与
   系统割裂的 RSCC 专用视觉网络。
2. 分类与分割结果来自可训练的空间证据头，不让语言模型凭文字生成像素结论。
3. 灾害报告由 Qwen 灾害 LoRA 负责，可利用基座已有的视觉语言能力，但必须受结构化
   证据约束。
4. 它不重复加载第二套视觉骨干，符合共享基座、权重体积和显存约束。
5. 与现有 `SharedVisionEncoder`、`SharedMLLMRuntime`、Qwen token 分类/分割头和
   LoRA 模块有明确的复用路径，工程风险低于重写完整网络。

本结论不等同于承诺“Qwen 粗粒度视觉 token 一定能够达到测绘级边界精度”。首版将
分割定义为**灾害空间证据**，必须通过真实数据门槛后才能决定是否对外宣传建筑级或
精细边界能力。

### 1.1 当前可行性判定

| 维度 | 判定 | 依据 |
| --- | --- | --- |
| 仓库工程可行性 | 高 | 已有共享 Qwen 运行时、双时相 token 提取、Qwen token 分类/分割头和 LoRA 模块范式 |
| 灾害分类与报告 | 中高 | RSCC 与现有便携数据可支持 PoC，但灾种、地域和无灾害负样本仍需补齐 |
| 受影响区域分割 | 中 | 架构可直接实现；真实效果取决于洪涝等像素标签恢复和 Qwen token 空间分辨率 |
| 建筑损伤等级分割 | 条件可行 | 需要原始 xBD 建筑多边形/损伤标签；当前便携 RSCC 内容不足以完成正式训练 |
| 12 GB 本地显卡开发 | 中 | 冻结特征头训练和量化 LoRA 可分阶段进行；正式联合训练宜使用更大显存设备 |
| 实际应用展示 | 中高 | 可先展示灾种候选、粗粒度证据图和受约束报告；不得提前宣传测绘级边界 |

因此项目可以进入详细设计和 R0 数据审计，但像素级 B 能力在数据闭环前仍是条件项，
不能仅凭 RSCC 文本标注宣布完成。

## 2. 设计依据与约束优先级

设计按以下事实源执行，发生冲突时以前者为准：

1. `CLAUDE.md`、`约束文档.md` 和 `模块开发模板.md`；
2. `docs/interface-spec.md`、`docs/coding-standards.md`、
   `docs/training-guide.md`、`docs/system-integration-acceptance-checklist.md`；
3. 当前代码事实源，包括 `modules/base_module.py`、`modules/__init__.py`、
   `orchestrator/src/execution.py`、后端能力目录与前端模块契约；
4. 各现有模块的 schema、详细设计和训练执行包；
5. RSCC 论文及本地参考代码。论文与代码只提供数据和任务设计参考，不覆盖本仓库规范。

必须遵守的硬边界：

- 模块继承 `BaseModule`，不得覆写统一 `__call__`。
- 模块内部不得调用其他模块或 Orchestrator。
- 只能通过 `get_shared_mllm_handle` / `get_shared_mllm_runtime` 复用唯一 Qwen
  基座，不得加载第二份 Qwen。
- 真实模式缺少任一必要权重时必须失败，禁止静默回退 mock。
- mock 只能显式启用，输出确定且可测试。
- 权重、训练缓存、原始数据和评测产物不得提交 Git。
- 新训练必须新建版本化执行包，不修改已冻结历史训练包。
- 代码、配置和文档不得写死开发机绝对路径。
- 后端只向前端暴露受控 Artifact URL，不暴露本地路径或原始 Base64。
- 未经项目负责人明确许可，不推送远端分支。

## 3. 模块责任边界

### 3.1 负责的能力

输入一组已经配准、同区域、前后时相顺序明确的遥感影像，模块一次执行同时返回：

1. 灾害类型候选及置信度；
2. 受影响区域证据掩膜；
3. 有标签支持时的建筑损伤等级证据掩膜与统计；
4. 由证据约束的中英文灾害变化报告；
5. 低置信度、配准风险、标签能力边界等质量警告。

这四类输出属于同一个“灾害评估”责任：判断灾害相关变化是什么、在哪里、程度如何，
并形成可读报告。因此它不是通过模块间串联拼成的组合任务。

### 3.2 首版不负责的能力

- 不估算人员伤亡、经济损失或救援需求。
- 不从单幅影像推断灾害发生时间、震级、风级等外部事实。
- 不把视觉上相似的破坏现象直接断言为唯一成因。
- 不承担影像配准；首版只做配准质量检查并拒绝或降置信度。
- 不承诺测绘级、地籍级或单体建筑轮廓精度。
- 不替代现有通用变化描述模块。通用模块回答“发生了什么变化”，本模块回答
  “这些变化是否构成灾害影响、属于何种灾害语义、影响区域在哪里，并给出证据化报告”。

## 4. 总体架构

```text
image_t1 ─┐
          ├─ Qwen Processor ─ Shared Qwen Visual Backbone ─ V1, V2, grid
image_t2 ─┘                                      │
                                                 ▼
                                  TemporalDisasterAdapter
                                  ├─ paired spatial tokens
                                  └─ pooled disaster queries
                                      │             │
                         ┌────────────┘             └────────────┐
                         ▼                                       ▼
                  HazardClassificationHead             DisasterEvidenceDecoder
                  灾害类别/未知判断                     ├─ affected-area mask
                                                      └─ building-damage mask
                         │                                       │
                         └────────── structured evidence ────────┘
                                                │
                                                ▼
                         Shared Qwen Base + disaster_assessment LoRA
                                                │
                                                ▼
                                  evidence-grounded disaster report
```

系统中始终只有一份 Qwen 基座。证据阶段使用关闭任务 adapter 的基础视觉会话；报告阶段
由共享运行时切换到 `disaster_assessment` LoRA。两阶段可能重复进行一次图像预处理/视觉
前向，但不会复制模型。首版优先保证运行时隔离和正确性；视觉 token 复用优化需单独设计，
不得通过绕过共享运行时锁来实现。

## 5. 组件设计

### 5.1 共享 Qwen 视觉骨干

复用 `shared.vision_encoder.SharedVisionEncoder`：

- 通过进程级 `SharedMLLMRuntime` 获取模型；
- 在 adapters disabled 的基础模型会话中提取空间 token；
- 对两期影像返回 `features_t1`、`features_t2`、`diff_features`、`grid_size` 和原图尺寸；
- 两期 token 形状不一致时明确失败，不做隐式裁剪或拉伸。

首版冻结 Qwen 视觉骨干。若冻结特征不能达到最低门槛，后续只能在新的训练轮次中评估
受控的视觉 LoRA；不得直接改为第二套视觉网络。

### 5.2 双时相灾害适配器

新增轻量 `TemporalDisasterAdapter`，建议起始配置为 `hidden_dim=256`、两层交互块、
4 个全局灾害查询 token。最终维度必须由参数量与显存测算确定。

处理流程：

1. 对 `V1`、`V2` 分别做 LayerNorm 和共享线性投影，得到同维空间 token；
2. 进行双向跨时相注意力，让前时相读取后时相、后时相读取前时相；
3. 融合 `H1`、`H2`、`H2-H1` 和 `abs(H2-H1)`，保留变化方向和变化强度；
4. 输出一组与 Qwen token 网格对应的灾害空间 token；
5. 使用学习型灾害查询 token 对空间 token 做注意力池化，输出全局灾害表征。

适配器只学习“前后时相之间哪些差异与灾害相关”，不重新学习完整视觉表征。它与论文
中的完整灾害网络不同，是挂接在 StarVision 共享 Qwen 视觉骨干上的任务适配层。

### 5.3 灾害分类头

分类头消费全局灾害查询表征，输出版本化灾害标签表上的 logits。推荐使用 sigmoid
多标签形式，以允许复合灾害和“不确定/其他”情况，不强迫所有样本做互斥 softmax。

初始候选标签只作为数据审计的起点：`flood`、`wildfire`、`earthquake`、`storm`、
`volcanic_eruption`、`tsunami`、`no_material_disaster_change`、`other_or_unknown`。
正式 `taxonomy_id` 必须在数据审计后冻结，代码不得把类别次序散落写死。

推理规则：

- 返回全部超过阈值的标签与置信度；
- 将最高置信度候选作为 `primary_hazard`；
- 若最高置信度低于阈值、配准检查失败或类别分布高熵，返回
  `other_or_unknown`，报告不得强行给出确定灾种；
- 类型标签表示模型对可见影响模式的判断，不自动等价于事件成因已被外部事实确认。

### 5.4 分割证据头

`DisasterEvidenceDecoder` 消费双时相适配器的空间 token，包含两个输出分支：

1. `affected_area`：背景/受影响区域二分类；
2. `building_damage`：背景、无明显损伤、轻微损伤、严重损伤、毁坏等版本化类别。

解码器可复用 `QwenSegmentationTokenHead` 的 token-grid 解码模式，并增加必要的轻量
多层卷积解码块。最终 logits 上采样到输入影像尺寸，输出无损 8-bit 类别索引 PNG；彩色
预览和叠加图只是展示产物，不能用于官方评测。

Qwen 最终 token 网格较粗，因此首轮目标是可解释的区域级热区和损伤证据。若需要建筑
轮廓级宣传，必须在事件隔离测试集上通过专门边界指标。未通过时，产品文案只能称为
“灾害影响区域证据”或“粗粒度损伤分布”。

### 5.5 灾害 LoRA 与证据注入

灾害报告使用共享 Qwen 基座上的独立 `disaster_assessment` LoRA。首版不修改 Qwen 的
`inputs_embeds` 或视觉 token 协议，而采用可审计的结构化证据注入：

1. 将分类头结果、影响比例、各损伤等级面积/数量、质量警告序列化为固定格式文本；
2. 将两期原图、任务指令和结构化证据共同交给灾害 LoRA；
3. 要求模型按固定章节输出“主要判断、可见影响、空间证据、不确定性”；
4. 后处理检查输出语言、禁止结论和证据一致性；不满足时重试一次，仍失败则返回错误或
   降级为确定性的结构化摘要。

这里的 Qwen 基座承担四个作用：理解双时相图像的高层语义、读取证据头的结构化结果、
组织灾害领域语言、生成用户可读报告。它不负责凭空生成像素掩膜，也不取代分类/分割头。

首版选择文本证据注入，是因为现有共享运行时已经支持图像 + 文本 + LoRA，但没有稳定的
任意软 token 注入契约。若后续需要把证据 token 直接接入语言层，应作为独立设计变更，
并补充共享运行时、并发锁、位置编码和回归测试。

## 6. 输入输出契约草案

### 6.1 输入

```json
{
  "type": "object",
  "required": ["image_t1", "image_t2"],
  "properties": {
    "image_t1": {"type": "string", "minLength": 1},
    "image_t2": {"type": "string", "minLength": 1},
    "language": {"type": "string", "enum": ["zh", "en"], "default": "zh"},
    "detailed": {"type": "boolean", "default": true},
    "confidence_threshold": {
      "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5
    }
  },
  "additionalProperties": false
}
```

首版只接受已配准且覆盖同一区域的双时相 RGB 影像。`image_t1` 必须早于 `image_t2`。
文件存在性、可解码性、尺寸、时相槽位和 token 网格一致性都必须验证。

### 6.2 成功输出

除 `BaseModule` 公共字段外，建议输出：

- `primary_hazard`、`hazard_confidence`、`hazards`、`taxonomy_id`；
- `affected_mask_png_base64`、`damage_mask_png_base64`、`overlay_png_base64`；
- `mask_width`、`mask_height`、`affected_ratio`、`damage_classes`；
- `report`、`language`、`quality_warnings`、`evidence_consistency`；
- `label_map_id`、`model_identity`，用于锁定分类表、分割表和权重身份。

其中：

- `hazards` 的每项包含 `label`、`confidence`、`detected`；
- `damage_classes` 的每项包含 `class_id`、`label`、`pixel_count`、`ratio`；
- 原始索引掩膜与彩色展示图必须分离；
- 后端 `result_adapter` 将三个 Base64 字段转成受控 Artifact，并从浏览器可见数据中移除
  Base64；建议 Artifact kind 为 `disaster_affected_mask`、`disaster_damage_mask` 和
  `disaster_assessment_overlay`；
- `quality_warnings` 至少覆盖低置信度、疑似未配准、能力范围外和边界过粗；
- 失败结果遵循公共 `error` / `error_type` 契约，不返回半真半假的成功结果。

正式实现前，以上草案必须落为 `docs/schemas/disaster-assessment.md` 和模块类中的严格
Draft-07 schema，并由 schema 测试锁定。

## 7. 数据方案与可行性

### 7.1 RSCC 的作用

RSCC 主要用于：

- 双时相灾害变化报告语料；
- 灾害事件/场景语义监督；
- 灾害 LoRA 的领域表达和变化描述训练；
- 事件级拆分、跨区域泛化和报告指标参考。

RSCC 不能单独满足像素级受影响区域与建筑损伤分割训练。论文的整体网络也不是本模块
要直接复制的工程架构。

### 7.2 分割监督

像素证据必须来自有合法使用权且身份可追溯的原始标注：

- xBD 建筑多边形与损伤等级可用于建筑损伤头；
- 洪涝范围需要对应的洪水/积水掩膜数据；
- 火灾、风暴等若没有像素标注，首轮只能训练分类与报告，不得伪造分割监督。

当前本地便携数据可支持洪涝方向的报告 PoC，但灾种和地域覆盖有限；当前 RSCC 便携内容
不包含足够的原始像素标签。因此在原始 xBD 等标注恢复并完成许可核对前，B 类像素能力
只能判定为“架构可实现、数据尚未闭环”。

### 7.3 数据治理

- 按灾害事件、地点和原始大图分组切分，禁止相邻 tile 跨 train/val/test 泄漏。
- 数据清单记录来源、许可、文件哈希、事件 ID、坐标/投影、标签版本和派生脚本版本。
- 不同任务标签缺失时使用显式监督掩码，不把“无标签”当作“无灾害”。
- 训练选择只看验证集；方案冻结后测试集只运行一次并保留审计记录。
- 应用或商业展示前必须完成数据许可证复核。研究可用不自动等于可商业分发。

## 8. 训练路线

所有训练在新的 `docs/training-execution/disaster-assessment-round1/` 执行包中定义，支持
`--dry-run`，数据和输出目录通过配置/CLI 传入。

### R0：数据审计与无训练基线

- 固定数据身份、事件级切分和标签表；
- 运行纯 Qwen/现有变化描述基线，记录分类、报告和幻觉率；
- 检查影像配准、尺寸、云层、缺图和标签分布；
- 计算类别不均衡和每个灾种可支持的任务头。

### R1：冻结 Qwen，训练适配器与证据头

- 使用关闭 LoRA 的共享 Qwen 视觉骨干离线缓存 token；
- 训练 `TemporalDisasterAdapter`、分类头和有监督的分割分支；
- 多任务损失建议由分类 BCE/Focal、影响区 Dice+CE、损伤等级 CE+Dice 组成；
- 每个损失只在对应标签存在时启用，并记录实际有效样本量；
- 依据验证集确定阈值和置信度校准参数。

### R2：灾害 QLoRA 报告训练

- 使用 4-bit QLoRA，初始优先语言侧 attention-only LoRA；
- 训练样本同时包含两期图像、结构化证据和目标报告；
- 先用真值证据稳定格式，再混入模型预测证据，降低训练/推理分布差异；
- 对灾害类别、面积、损伤等级等关键事实增加一致性检查；
- 中文输出采用“英文事实生成 + 受控中文本地化”还是直接双语训练，由验证结果决定，
  但 `language` 契约必须真实满足。

### R3：可选联合优化

只有 R1/R2 未达到门槛时才评估：

- 解冻灾害适配器与 LoRA 做小学习率联合训练；
- 或引入受控视觉 LoRA；
- 不默认解冻完整 Qwen，也不引入第二视觉骨干。

## 9. 评测与放行门槛

具体阈值在 R0 数据审计后写入评测配置，不能在看到测试集结果后修改。至少覆盖：

### 分类

- Macro-F1、每类 F1、AUROC；
- 事件级而非 tile 级汇总；
- Expected Calibration Error 或 Brier Score；
- `other_or_unknown` 与无实质灾害变化的拒识表现。

### 分割证据

- 影响区 mIoU、Dice、Precision、Recall；
- 建筑损伤 Macro-F1、每类 IoU；
- 完整大图拼接后的指标，不能只报小切片；
- 边界 F1 或 Boundary IoU，用于决定能否声称精细边界。

### 报告

- BLEU-4、METEOR、ROUGE-L、CIDEr 仅作可比性指标；
- 灾种、方向、面积等级、损伤等级的结构化事实一致率；
- 幻觉率、禁止结论率、低置信度下的拒答/保守表达率；
- 中英文语言契约通过率。

### 系统

- 单模块增量参数量、权重体积、峰值显存、冷/热启动时延；
- 共享基座实例数必须为 1；
- 默认目标为增量参数不超过 20M、硬上限 30M，峰值显存不超过项目约束。
  具体 LoRA rank 与适配器宽度必须先通过参数量脚本验算，不能凭经验宣称合规。

放行采用分层结论：分类/报告可单独达到 PoC，受影响区域可达到区域级证据，建筑损伤只有
在像素数据与边界指标同时过关后才能进入实际应用展示。

## 10. 工程目录与集成触点

实现阶段按模板新增：

```text
modules/disaster_assessment/
├── __init__.py
├── README.md
├── src/
│   ├── __init__.py
│   ├── module.py
│   ├── model.py
│   └── utils.py
├── configs/
│   ├── default.yaml
│   └── eval.yaml
├── weights/
│   └── .gitkeep
├── tests/
│   ├── test_module.py
│   └── test_schema.py
├── scripts/
│   ├── train.py
│   └── evaluate.py
└── outputs/
    └── .gitkeep
```

同时更新并测试：

- `modules/__init__.py` 的 `MODULE_SPECS`；
- `configs/default.yaml` 和 `configs/loader.py` 的共享 MLLM、适配器、证据头配置；
- 统一 `scripts/train_module.py`、`scripts/evaluate.py`、`scripts/accept_module.py` 分发；
- `backend/domain/module_catalog.py` 的双时相资产角色、可选参数和 Artifact kinds；
- Fake/Real Worker、权重存在性检查和 `result_adapter`；
- OpenAPI 快照、模块目录测试、Worker E2E 和 Artifact 安全测试；
- 前端 `ModuleName`、表单契约、双时相上传、结果适配、灾害报告和双掩膜展示；
- `docs/modules/disaster-assessment.md`、`docs/schemas/disaster-assessment.md`、
  `docs/README.md` 与相关合规文档。

Orchestrator 组合任务若要引用本模块结果，必须使用当前 `task_id` + `input_bindings` 契约，
不得使用旧文档遗留的 `_dep_result` 写法。

## 11. 错误处理与安全

- 缺图、图像损坏、时相尺寸/token 网格不一致、权重身份不匹配：明确错误。
- 疑似未配准：默认拒绝像素结论，或返回带强警告的低置信度结果；具体策略由 R0 校准。
- 低置信度/能力范围外：分类返回 unknown，报告使用保守措辞。
- LoRA 报告失败但证据头成功：不得把整次执行伪装为完全成功；实现阶段需在严格失败与
  标准化 `partial` 支持之间依据公共接口能力做选择。当前 `BaseModule` 只定义
  success/error，因此首版默认整体返回 error，并保留内部诊断。
- 日志不得打印完整 Base64、用户本地路径、训练样本正文或权重绝对路径。
- Artifact 必须经后端权限校验；前端不得加载 `file://` 或非受控外域 URL。

## 12. 测试与验收策略

### 模块单元测试

- 输入 schema、公共输出字段和 additionalProperties；
- 双时相顺序、尺寸与 token 网格校验；
- 适配器和两类头的 shape、dtype、device、梯度与空标签行为；
- 分类 unknown 规则、掩膜索引无损性和报告证据一致性；
- mock 显式性、确定性与真实模式缺权重失败；
- 共享运行时只加载一个 Qwen，基础视觉会话不受其他 LoRA 污染；
- 灾害 LoRA adapter 切换和生成参数；
- 训练/评测脚本 `main(argv=None) -> int` 与 `--dry-run`。

### 集成验收

- `python scripts/accept_module.py --module disaster_assessment`；
- 根测试、后端测试、前端测试和 OpenAPI 快照全部通过；
- Fake Worker 只验证协议，Real Worker 验证真实权重，E2E 验证用户链路，三者分开报告；
- 双掩膜经后端转换为受控 Artifact，任务快照中没有 Base64 和服务器路径；
- 资源报告证明单 Qwen 实例、增量权重和峰值显存符合约束；
- 至少一组真实双时相样例完成分类、证据图、报告和前端展示闭环。

## 13. 主要风险与缓解

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| Qwen token 网格过粗 | 建筑边界与小目标损伤不准 | 先定位为区域证据；用边界指标设宣传门槛；只在新轮次评估视觉 LoRA/轻量解码增强 |
| 本地像素标签缺失 | B 类分割无法正式训练 | 恢复 xBD 等原始标注，做许可证和身份审计；无标签灾种不训练对应掩膜 |
| RSCC 地域/灾种偏置 | 跨事件泛化差 | 事件级划分、跨区域测试、类别重采样与 unknown 校准 |
| 分类结论与报告冲突 | 用户难以信任 | 固定证据序列化、事实一致性检查、低置信度保守输出 |
| 两阶段视觉前向增加时延 | 用户体验下降 | 首版先测量；后续设计安全 token 复用，不复制基座 |
| LoRA + 头参数超预算 | 不符合仓库资源约束 | 实现前参数量验算，按预算调整 rank、hidden_dim 和层数 |
| 许可证不允许应用展示 | 无法交付 | 训练前建立许可门禁，区分研究评测、内部演示和可分发权重 |

## 14. 与其他候选路线的最终比较

| 路线 | 优点 | 关键问题 | 决策 |
| --- | --- | --- | --- |
| 仅灾害 LoRA | 改动最小，报告能力强 | 分类不可校准，无法提供可信像素证据，容易幻觉 | 不作为主线 |
| 共享 Qwen + 双时相适配器 + 证据头 + 灾害 LoRA | 保持多模态基座，证据与语言职责清晰，增量参数可控 | 粗 token 限制边界，训练数据需补齐 | **正式主架构** |
| 独立灾害视觉网络 + Qwen 报告 | 分割指标上限可能更高 | 重复骨干、偏离共享基座、资源与集成成本高 | 仅作为未来对照实验，不进入首版 |

## 15. 后续决策门

本设计获得确认后，下一步才编写逐文件实施计划，不直接开始编码。实施计划必须先完成：

1. 数据与许可证审计清单；
2. 正式 taxonomy / label map；
3. 适配器、LoRA 的参数量与显存测算；
4. 模块 schema 与 Artifact 契约定稿；
5. R0/R1/R2 的可复现实验配置和验收阈值；
6. 对前端“双掩膜 + 报告”展示交互的确认。

未经负责人许可，不提交远端；未经本设计评审通过，不进入代码实现。
