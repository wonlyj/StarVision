# 灾害评估模块详细设计

> 模块名：`disaster_assessment`
> 类名：`DisasterAssessmentModule`
> 设计版本：v1.0
> 当前状态：EBD-only 训练代码和 Round 2 执行包已完成；4090 R0、真实 checkpoint/LoRA 与真实验收尚未执行
> 当前数据：仅本地 EBD 与其 RSCC 描述；xBD 不在本轮范围内
> 主要指标：分类 Macro-F1、建筑损伤 Macro-F1/mIoU、报告事实一致率、禁止结论率

## 1. 模块定位

> EBD-only 训练阶段只提供灾种、建筑损伤和证据约束报告；广义受影响区域能力为 `unavailable`，不得把建筑损伤 footprint 表述为 affected area。

灾害评估模块接收同一区域的灾前/灾后遥感影像，回答四个相互约束的问题：

1. 可见变化更符合哪类灾害影响模式；
2. 有建筑损伤监督时，各损伤等级如何分布；
3. 如何把以上视觉证据组织成不夸大、不越界的中英文评估报告。

EBD-only 版本不回答“广义受影响区域位于哪里、占比多大”：EBD 建筑损伤掩膜不能替代洪涝、火烧
或整体灾害影响范围。运行时以 `capabilities.affected_area="unavailable"` 表达这一限制。

本模块是 StarVision 遥感多模态大模型体系的一部分，不是把 RSCC 论文网络原样复制进系统。
它复用项目唯一的 Qwen 多模态基座，在共享视觉 token 上增加轻量双时相适配器和证据头，再由
同一 Qwen 基座上的灾害 LoRA 生成报告。

模块内部禁止调用其他任务模块。分类、掩膜和报告必须在一次独立模块执行中完成。

## 2. EBD-only 实施合同（本轮覆盖旧通用草案）

本轮的正式架构仍是“共享 Qwen 视觉骨干 + 双时相灾害适配器 + 分类/分割证据头 + 灾害 LoRA”，但
证据头仅保留灾种分类与建筑损伤分支。`affected-area` 分支不参与缓存、损失、评测、输出或 release
threshold；即使底层通用模型代码中存在兼容分支，也不得在 `ebd_only: true` 运行时调用或对外暴露。

| 组件 | Round 2 行为 | 禁止行为 |
| --- | --- | --- |
| 共享 Qwen 视觉骨干 | 冻结并为前/后时相提取 token | 复制第二套 Qwen 或让文本替代像素监督 |
| 双时相适配器 | 训练时相交互 token | 混合不同事件的 tile 切分 |
| 灾种头 | 训练多标签灾种 | 从 caption 的灾害等级/伤亡等文本直接学习结论 |
| 建筑损伤头 | 使用 EBD post mask 的 0–4 类监督 | 将无建筑标注样本伪标为全背景 |
| 灾害 LoRA | 使用通过安全审计的原始英文 RSCC `change_caption` | 将 caption 改写为固定模板、从文本伪造受影响面积结论 |

R0 先保留并审计自然英文描述、检查重复率和风险表述、按事件切分；R1 用 train split 训练冻结-token
头；R2 只对自动选出的最终 head seed 做英文 QLoRA。checkpoint 选择只看 dev split，official test 不参与选择。完整执行入口为
[`../training-execution/disaster-assessment-round2/`](../training-execution/disaster-assessment-round2/README.md)。

Round 2 采用顺序搜索而非固定参数或笛卡尔积：先在 `hidden_dim=128/192/256` 中筛选容量，再对
自动选出容量后筛选 `5e-5/1e-4/2e-4` 学习率；最终按 17、42、73 三个 seed 复现并自动选择。每一步只读 train/dev，
自动选择记录写入运行目录，无人工 H1/H2/H3 签署；官方 test 在生成同 seed LoRA 后调用。

## 3. 与现有模块的架构区别

| 模块 | 视觉处理 | 任务输出 | Qwen 的作用 |
| --- | --- | --- | --- |
| `change_captioning` | Qwen 直接读取两期影像 | 通用变化文本 | 视觉理解与文本生成主体 |
| `change_detection` | 独立轻量变化检测器 | 二值变化掩膜 | 不参与该模块像素推理 |
| `semantic_segmentation` | 当前默认任务专属轻量编码器；另有 Qwen token 路线 | 单期地物类别掩膜 | 可作为冻结 token 特征源 |
| `disaster_assessment` | 共享 Qwen 视觉 token + 双时相灾害适配器 | 灾种、建筑损伤等级、报告（EBD-only） | 同时作为共享视觉骨干和灾害报告基座 |

通用变化描述关注“新增、减少、替换了什么”。灾害评估关注“哪些变化构成灾害影响证据、属于
什么灾害语义、影响在哪里、置信度与局限是什么”。灾害模块不能把普通建设变化直接解释为灾害。

## 3. 责任边界

### 3.1 模块负责

- 双时相影像合法性、尺寸和空间 token 网格一致性检查；
- 版本化灾害标签上的多标签分类与未知类别处理；
- 建筑损伤等级索引掩膜与像素统计；
- 结构化证据驱动的中文或英文评估报告；
- 低置信度、疑似未配准、空间证据粗糙和类别范围外提示；
- checkpoint、标签表和 LoRA 身份输出。

### 3.2 模块不负责

- 影像几何配准、正射校正和坐标系转换；
- 人员伤亡、经济损失、救援优先级或物资需求估计；
- 震级、风级、火灾等级等需要外部传感器或权威数据的事实；
- 地籍级、测绘级或单体建筑精确轮廓承诺；
- 调用变化检测、语义分割或变化描述模块补全自身结果；
- 在缺少真实像素监督时用文本 caption 伪造分割标签。

## 4. 主架构

```text
image_t1 ─┐
          ├─ Qwen Processor ─ Shared Qwen Visual Backbone ─ V1, V2, grid
image_t2 ─┘                                      │
                                                 ▼
                                  TemporalDisasterAdapter
                                  ├─ spatial disaster tokens
                                  └─ pooled disaster queries
                                      │             │
                         ┌────────────┘             └────────────┐
                         ▼                                       ▼
                HazardClassificationHead              DisasterEvidenceHeads
                灾害候选/unknown                      └─ building-damage logits
                         │                                       │
                         └────────── structured evidence ────────┘
                                                │
                                                ▼
                         Shared Qwen Base + disaster_assessment LoRA
                                                │
                                                ▼
                                 evidence-grounded bilingual report
```

系统中只能存在一份 Qwen 基座。证据阶段在关闭任务 LoRA 的基础会话中提取视觉 token；报告阶段
由共享运行时切换到 `disaster_assessment` LoRA。首版允许两个阶段分别执行视觉前向，以保持共享
运行时隔离和并发锁正确；后续 token 复用优化必须另行设计，不能绕过共享运行时。

## 5. 共享 Qwen 视觉骨干

### 5.1 复用现有能力

模块使用 `shared.vision_encoder.SharedVisionEncoder`，不直接调用
`Qwen2VLForConditionalGeneration.from_pretrained()`。`encode_pair()` 已提供：

- `features_t1`：形状 `[T, D]` 的前时相空间 token；
- `features_t2`：形状 `[T, D]` 的后时相空间 token；
- `diff_features`：`features_t2 - features_t1`；
- `grid_size`：合并后的 token 网格 `(H_grid, W_grid)`；
- 两期原图尺寸和输出特征维度。

两期特征形状不一致时共享编码器必须失败。本模块不得隐式裁剪 token、拉伸影像或用均值池化
把不同网格强行对齐。

### 5.2 Qwen 在本模块中的具体作用

Qwen 基座承担四项明确职责：

1. 为两期遥感影像提供共享的空间视觉表示；
2. 为灾害适配器保留地物、场景和上下文语义；
3. 在报告阶段联合读取两期原图和证据头的结构化结果；
4. 通过灾害 LoRA 生成用户可读、语言正确且包含不确定性的报告。

Qwen 不负责凭文本生成掩膜，也不能用语言概率代替分类头的校准置信度。

## 6. 双时相灾害适配器

### 6.1 输入输出

`TemporalDisasterAdapter` 接收批量化后的 `V1,V2 ∈ R^(B×T×D)`，输出：

- `spatial_tokens ∈ R^(B×T×d)`：与 Qwen token 网格一一对应的灾害空间特征；
- `global_tokens ∈ R^(B×Q×d)`：由学习型灾害 query 聚合的全局表征。

建议初始超参数：

| 参数 | 初始值 | 说明 |
| --- | --- | --- |
| `feature_dim` | 1024 | 由共享视觉编码器配置与 checkpoint 锁定 |
| `hidden_dim` | 256 | 需在参数量测算后确认 |
| `num_heads` | 4 | 必须整除 `hidden_dim` |
| `num_queries` | 4 | 聚合多种灾害影响模式 |
| `dropout` | 0.0 | 首轮冻结特征训练的可复现默认值 |

### 6.2 时相交互

处理顺序为：

1. 两期 token 分别 LayerNorm，再通过共享线性投影降到 `hidden_dim`；
2. 前时相 query 读取后时相 key/value，后时相 query 读取前时相 key/value；
3. 拼接 `H1`、`H2`、`H2-H1`、`abs(H2-H1)` 及双向注意力结果；
4. 使用轻量 MLP 融合并残差归一化，得到空间灾害 token；
5. 学习型灾害 query 对空间 token 做 cross-attention，得到全局 token。

有符号差分保留变化方向，绝对差分表达变化强度。双向 cross-attention 让模型学习“灾前状态如何
解释灾后观测”与“灾后状态相对灾前缺失了什么”，而不是只做像素相减。

## 7. 分类与分割证据头

### 7.1 灾害分类头

分类头对 `global_tokens` 做平均池化和两层 MLP，输出版本化标签表上的 raw logits。使用 sigmoid
多标签训练而非强制互斥 softmax，以允许复合灾害影响和未知情况。

候选 `starvision-disaster-hazards-v1` 标签：

1. `flood`
2. `wildfire`
3. `earthquake`
4. `storm`
5. `volcanic_eruption`
6. `tsunami`
7. `no_material_disaster_change`
8. `other_or_unknown`

正式类别顺序由 checkpoint 元数据锁定。若最高概率低于请求阈值、预测高熵或输入超出训练分布，
`primary_hazard` 必须为 `other_or_unknown`。

### 7.2 受影响区域头

输入 `spatial_tokens`，按 `grid_size` 还原二维特征图，经过轻量卷积解码器得到背景/受影响区域
二分类 logits，再双线性上采样到原图尺寸。输出为 8-bit 索引 PNG：

- 0：背景；
- 1：受影响区域。

### 7.3 建筑损伤头

建筑损伤分支使用独立解码器，候选 `xbd-building-damage-5class-v1`：

- 0 `background`
- 1 `no_visible_damage`
- 2 `minor_damage`
- 3 `major_damage`
- 4 `destroyed`

该分支必须由原始建筑多边形/损伤等级栅格监督。RSCC caption 不能作为像素标签。没有有效损伤
监督的样本通过 `damage_valid=false` 从该损失中排除，不能当作全背景。

### 7.4 空间精度边界

Qwen 最终 token 网格比原图粗，上采样不能恢复已经丢失的边界信息。首版产品语义是“灾害空间
证据”与“粗粒度损伤分布”。只有在事件隔离测试集上通过 Boundary IoU/Boundary F1 门槛后，
才允许宣传建筑轮廓级能力。

## 8. 灾害 LoRA 与证据约束报告

### 8.1 共享运行时

报告句柄必须通过：

```python
get_shared_mllm_handle(
    config,
    adapter_name="disaster_assessment",
    adapter_path="modules/disaster_assessment/weights/lora_adapter",
)
```

获得。模块不得持有第二个基础模型。共享运行时当前最多同时加载一个 LoRA，任务会话负责串行化
adapter 切换；模块不得在活动会话外直接调用 `set_adapter()`。

### 8.2 结构化证据注入

首版不修改 Qwen `inputs_embeds`，而把证据头结果序列化为稳定 JSON 文本，包括：

- `primary_hazard`
- `hazard_confidence`
- `affected_ratio`
- `damage_classes`
- `quality_warnings`

两期原图、任务指令和证据 JSON 一起进入 Qwen chat template。报告按固定章节生成：

1. 主要判断；
2. 可见影响；
3. 空间证据与损伤分布；
4. 不确定性与限制。

选择文本证据注入是因为现有共享运行时已经稳定支持图像、文本和 LoRA，但尚无任意软 token
注入合同。未来如需直接注入证据 token，必须更新共享运行时、位置编码、并发锁和回归测试。

### 8.3 事实约束

报告后处理至少校验：

- 灾种标签是否与 `primary_hazard` 一致；
- 影响比例与损伤等级是否超出结构化证据；
- `language` 是否与实际输出语言一致；
- 是否出现伤亡、经济损失、救援建议、灾害等级或唯一成因等禁止结论。

首次校验失败时允许使用同一 LoRA 重试一次。再次失败时模块整体返回 `error`；在 BaseModule
尚未提供标准化 `partial` 状态前，不把“证据成功、报告失败”伪装成完整成功。

## 9. 推理流程

```text
1. Draft-07 校验输入字段与附加字段
2. 读取并 EXIF 转正两期 RGB 影像
3. 验证同尺寸、同区域前置条件和时相顺序约定
4. SharedVisionEncoder.encode_pair() 提取冻结 Qwen token
5. TemporalDisasterAdapter 生成空间/全局灾害 token
6. 分类头输出 sigmoid 概率与 unknown 判定
7. 两个证据头输出原图尺寸索引掩膜
8. 计算 affected_ratio、damage_classes 和质量警告
9. 序列化证据并调用共享 Qwen + disaster LoRA
10. 校验报告事实、语言和禁止结论
11. 编码两张索引 PNG 与一张展示叠加 PNG
12. BaseModule 注入公共成功字段与耗时
```

任何阶段异常均由 `BaseModule.__call__` 转换为标准 `error` 结果。子类不得覆写 `__call__`。

## 10. 输入输出接口摘要

完整 Draft-07 合同见 [`../schemas/disaster-assessment.md`](../schemas/disaster-assessment.md)。

### 输入

| 字段 | 必填 | 默认 | 说明 |
| --- | --- | --- | --- |
| `image_t1` | 是 | — | 较早时相/灾前影像 |
| `image_t2` | 是 | — | 较晚时相/灾后影像 |
| `language` | 否 | `zh` | `zh` 或 `en` |
| `detailed` | 否 | `true` | 报告详细程度 |
| `confidence_threshold` | 否 | `0.5` | 灾害标签判定阈值 |

### 成功输出组

| 输出组 | 字段 |
| --- | --- |
| 分类 | `primary_hazard`, `hazard_confidence`, `hazards`, `taxonomy_id` |
| 像素证据 | `affected_mask_png_base64`, `damage_mask_png_base64`, `overlay_png_base64` |
| 统计 | `mask_width`, `mask_height`, `affected_ratio`, `damage_classes`, `label_map_id` |
| 报告 | `report`, `language`, `evidence_consistency`, `quality_warnings` |
| 身份 | `model_identity.base_model_id`, `head_checkpoint_id`, `lora_adapter_id` |

## 11. 数据设计

### 11.1 RSCC 的作用

RSCC 用于灾害事件/场景语义、双时相报告语料、灾害 LoRA 领域表达和跨事件报告评测。它不单独
提供本模块要求的完整像素监督。

### 11.2 EBD 建筑损伤标注与能力边界

- 当前只使用 EBD post mask 的 0–4 建筑损伤等级监督；
- 当前没有洪涝、火灾等广义受影响区域掩膜，故该能力不训练、不输出、不评测；
- 若未来接入已获独立许可的 xBD 或范围标注，必须新建数据版本与执行包，不能修改本 Round 2；
- 数据清单必须记录事件 ID、地点、来源、许可、SHA256 和派生脚本版本。

### 11.3 切分规则

按灾害事件、地点和原始大图分组切分。同一事件的相邻 tile 不得跨 train/dev/test。测试集只能在
方案、阈值和 checkpoint 选择冻结后运行一次。

## 12. 训练路线

本轮真实训练只允许使用 `docs/training-execution/disaster-assessment-round2/` 冻结的执行包；不得在 4090
主机修改该包。

### R0：数据与无训练基线

- 审计数据路径、来源字段、SHA256、事件划分、标签分布和像素监督覆盖；
- 记录纯 Qwen/现有变化描述基线的分类与报告表现；
- 冻结 taxonomy、damage label map、split seed 和放行阈值；
- 任一强制数据、质量或环境门禁失败时停止后续训练。

### R1：冻结 Qwen，训练适配器与证据头

在关闭 LoRA 的基础会话中缓存 Qwen token，只训练 `TemporalDisasterAdapter`、灾种头和建筑损伤头。

多任务损失：

```text
L = λ_hazard · BCE/Focal
  + λ_damage · (CrossEntropy + Dice)
```

每个分支仅对 `*_valid=true` 的样本计算。无有效标签时返回与 logits 相连的零损失，保持 autograd
正确。容量和学习率由开发集顺序搜索并自动选择；三 seed head 复训后，按开发集指标自动选择最终 seed，
只为该 seed 训练一份 QLoRA。官方测试集只在生成同 seed LoRA 与 deployment 记录后运行。

### R2：灾害 QLoRA

- 4-bit QLoRA，初始只训练语言侧 attention target；
- 样本包含两期影像、结构化证据和目标报告；
- 先使用真值证据稳定报告格式，再混入模型预测证据降低训练/推理偏差；
- 保存 PEFT adapter，不复制基础 Qwen 权重。

### R3：条件联合优化

只有 R1/R2 未达验证门槛时，才在新实验中评估适配器+LoRA 小学习率联合训练或受控视觉 LoRA。
不默认解冻完整 Qwen，不引入第二视觉骨干。

## 13. 评测指标

### 分类

- Macro-F1、每类 F1、AUROC；
- Expected Calibration Error 或 Brier Score；
- `other_or_unknown` 与无实质灾害变化的拒识表现；
- 事件级汇总，不能只报 tile 级结果。

### 像素证据

- 建筑损伤 Macro-F1、每类 IoU；
- 原始大图拼接后指标；
- Boundary IoU/Boundary F1，决定可宣传的空间精度级别。

### 报告

- BLEU-4、METEOR、ROUGE-L、CIDEr 作为可比性指标；
- 灾种、影响比例和损伤等级事实一致率；
- 禁止结论率、幻觉率、低置信度保守表达率；
- 中英文实际语言合同通过率。

## 14. checkpoint 与身份

证据头 checkpoint 建议使用单一 bundle：

```text
format_version: 1
architecture: qwen_temporal_disaster_heads_v1
feature_dim / hidden_dim / num_heads / num_queries
hazard_labels / damage_labels
taxonomy_id / label_map_id
adapter_state_dict / heads_state_dict
```

加载时必须拒绝错误 architecture、空/重复类别、特征维度不一致和不完整 state dict。生产输出的
`model_identity` 必须能关联基础 Qwen、证据头 checkpoint 与灾害 LoRA 的受控 SHA256/版本身份。

## 15. 配置草案

```yaml
disaster_assessment:
  enabled: true
  mock_mode: false
  checkpoint: "modules/disaster_assessment/weights/disaster_heads.pth"
  adapter_name: "disaster_assessment"
  adapter_path: "modules/disaster_assessment/weights/lora_adapter"
  device: "cuda:0"
  precision: "bf16"
  confidence_threshold: 0.5
  detailed: true
  max_report_tokens: 256
  temporal_adapter:
    hidden_dim: 256
    num_heads: 4
    num_queries: 4
    dropout: 0.0
  vision_encoder:
    type: "shared_mllm"
    feature_dim: 1024
    projection: "adaptive_avg_pool"
```

`shared_mllm` 由 `configs.loader.build_module_configs()` 注入，模块局部 YAML 不复制基础模型绝对路径。

## 16. 资源约束

- Qwen 基座实例数：必须为 1；
- 模块增量参数目标：不超过 20M；硬上限 30M；
- head bundle 与 LoRA 不计入基础 Qwen 重复权重；
- 峰值显存遵守项目目标 6 GB、硬上限 8 GB 的系统口径；
- 本地 12 GB 显卡适合冻结特征头训练、量化 LoRA 和推理验证；正式联合训练优先 24 GB 设备；
- 实现前使用参数量脚本验算 `hidden_dim`、层数和 LoRA rank，不能凭估计宣称合规。

## 17. 错误与质量警告

### 必须失败

- 输入缺失、未知输入字段或非法阈值；
- 图像不存在、损坏或无法解码；
- 两期尺寸/token 网格不一致；
- 生产 checkpoint 或 LoRA 缺失；
- checkpoint taxonomy/维度/state dict 不一致；
- 报告为空、语言不符且本地化失败、事实一致性重试失败。

### 可以成功但必须警告

| warning | 触发含义 |
| --- | --- |
| `low_hazard_confidence` | 最高灾害概率低或输出 unknown |
| `suspected_pair_misalignment` | 配准质量检查提示像素证据不稳定 |
| `coarse_spatial_evidence` | 当前 token 网格只支持粗粒度证据 |
| `out_of_taxonomy` | 视觉模式不属于已训练标签范围 |

## 18. Web Artifact 合同

Worker 实现后必须把 Base64 外部化：

| 模块字段 | Artifact kind |
| --- | --- |
| `damage_mask_png_base64` | `disaster_damage_mask` |
| `overlay_png_base64` | `disaster_assessment_overlay` |

前端主要显示两期输入和 `disaster_assessment_overlay`，并提供两张索引 mask 的受控查看/下载。
浏览器不得接收服务器路径、原始 Base64、`file://` 或非受控域名 URL。

## 19. 测试与验收

### 模块测试

- Draft-07 Schema 与 canonical 文档逐字段一致；
- mock 显式、确定且无需 CUDA；
- 时相适配器、灾种头和建筑损伤头的 shape/dtype/device/梯度；
- 缺失标签不贡献错误损失；
- unknown 阈值、掩膜索引、统计与报告事实一致性；
- 共享 Qwen 基座只加载一次，基础视觉会话不受其他 LoRA 污染；
- 真实模式缺权重明确失败；
- 训练/评测脚本 `main(argv=None) -> int` 与 `--dry-run`。

### 系统验收

- 模块目录、后端目录与前端 ModuleName 同时登记；
- 双时相资产角色正确；
- EBD-only 的两个 Base64 字段全部变为 Session 保护 Artifact；
- Fake、Real 与浏览器 E2E 分别记录，不能相互替代；
- 分类、建筑损伤证据、报告和质量警告在真实样例中闭环；
- 资源报告证明单 Qwen、增量参数和峰值显存符合约束。

## 20. 当前实现状态

截至 2026-08-26：

- 已完成主架构可行性评估与设计冻结；
- 已冻结本模块输入输出 Schema，并完成模块、训练/评测、后端能力目录和前端接入；
- 三个 Base64 字段已由 Worker 边界外置为 Session 保护 Artifact；
- 自动化测试、训练/评测 dry-run 和 Fake Worker 展示闭环已经完成；
- 尚未完成原始像素数据与许可证闭环；
- 尚无可用于 Real Worker 的 head checkpoint 或灾害 LoRA；
- 不得把当前状态描述为模块已训练、已通过真实验收或已达到发布指标。

真实训练必须从
[`../training-execution/disaster-assessment-round2/`](../training-execution/disaster-assessment-round2/README.md)
开始 R0，并按不可变清单执行顺序搜索、R1/R2 与官方评测；历史逐文件计划只用于追溯实现过程。

---

> **相关文档**：
> - [灾害评估 JSON Schema](../schemas/disaster-assessment.md)
> - [BaseModule 接口规范](../interface-spec.md)
> - [Web API 请求映射](../api-request-mapping.md)
> - [前端状态与结果合同](../frontend-state-result-dto.md)
> - [主架构设计决策](../superpowers/specs/2026-08-26-disaster-assessment-mllm-design.md)
