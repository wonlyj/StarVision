# 洪灾变化描述模块详细设计

> 模块名：`flood_change_captioning`
> 类名：`FloodChangeCaptioningModule`
> 设计版本：v0.2
> 当前阶段：实现与 R0 数据审计进行中；尚未启动真实训练、不接入前后端
> 训练数据：RSCC 中的 EBD `PAKISTAN-FLOODING` 与 xBD `midwest-flooding` 交集样本
> 主指标：CIDEr-D、BLEU-4、METEOR、ROUGE-L、洪灾证据覆盖率、禁止结论率、描述多样性

## 1. 模块定位

本模块接收同一区域、已按时间顺序排列的两张遥感影像。调用方已经确认该影像对属于洪灾
事件范围；模块不执行多灾种分类，而是直接描述灾前到灾后的可见洪灾变化。

首版重点学习以下信息：

1. 水体新增、扩张以及可见颜色或浑浊度变化；
2. 建筑、道路、农田和植被被水体覆盖或包围；
3. 水面覆盖的大致方向、位置和范围；
4. 灾前可见而灾后消失、被遮挡或难以辨认的对象；
5. 当证据不足时使用保守表达；允许在证据或训练文本支持时描述灾害等级、损失、因果和永久毁坏，但不报告人员伤亡或精确受淹面积。

该模块是洪灾领域的变化描述工具，不是洪灾检测器、洪水范围分割器或建筑损伤评级器。
即使调用方确认事件为洪灾，某个局部 tile 仍可能没有明显积水变化；此时应报告“未观察到明确的
洪灾相关变化”，不得为了满足任务名称而强行生成淹没结论。

建设、拆除或其他一般地物变化不属于公开输出。若变化证据只能支持建设/拆除，或者只能支持云影、
季节、光照、视差、配准偏移等伪变化，模块不得描述这些变化，而应进入“未观察到明确洪灾变化”路径。

## 2. 与现有模块的边界

| 模块 | 是否判断灾种 | 是否输出掩膜 | 主要输出 |
| --- | --- | --- | --- |
| `change_captioning` | 否 | 否 | 通用地物变化描述 |
| `disaster_assessment` | 是，多灾种 | 建筑损伤掩膜 | 灾种、损伤与证据报告 |
| `flood_change_captioning` | 否，调用前已知为洪灾 | 否 | 洪灾前后时相自然变化描述 |

本模块不得导入或调用上述模块。它只复用项目允许共享的 Qwen 基座运行时和视觉特征接口。

## 3. 前一轮问题复盘与本轮约束

### 3.1 多灾种分类错误会级联污染描述

前一轮 xBD 补充测试中，地震和洪灾样本大量被分类为风暴或火山喷发，报告生成器随后忠实地
描述了错误灾种。新模块删除多灾种分类头和 `primary_hazard` 决策，避免这种级联错误。

### 3.2 xBD 原始数据没有变化描述

xBD 原始包只提供双时相影像、建筑多边形和建筑损伤标签。训练文本来自 RSCC 的
`RSCC_qvq.jsonl` 中 `change_caption` 字段，必须按标准化文件 stem 与 xBD 原始样本匹配，不能把
xBD 标签 JSON 误认为 caption 来源。

### 3.3 manifest 中 caption 不能错误变成 null

此前数据转换存在源字段有文本、训练 manifest 却为 null 的风险。本轮转换合同固定读取
`change_caption`，并在训练前逐条验证：caption 非空、图片存在、样本身份唯一、来源可追溯。
训练集出现空 caption 时直接失败，不允许写占位文本或静默跳过后继续宣称全量训练。

### 3.4 固定安全模板会导致 LoRA 模板坍缩

此前把自然 caption 改写成少量固定报告模板，导致 LoRA 对不同图像生成高度重复的句式。本轮：

- 通过质量规则的 RSCC 原始英文 caption 原样作为目标；
- 含危险结论的 caption 整条隔离，不改写成统一模板；
- 不使用由标签拼接生成的目标句子；
- 训练前和评测后都计算精确重复率、规范化模板簇占比、Distinct-1/2 与 Self-BLEU；
- 多样性不达门槛时不得仅凭 BLEU/CIDEr 宣布成功。

### 3.5 原始 caption 含不可靠等级和损失措辞

RSCC/xBD caption 中可能出现 `Disaster Level`、`Level 3`、`catastrophic`、`complete destruction` 等
质量审计必须隔离含人员伤亡、救援优先级、建设/拆除、伪变化，或把“被水遮挡”直接写成“已毁坏”
的样本；灾害等级、经济损失、确定因果和永久毁坏是用户允许的自然英文训练内容。

### 3.6 建筑损伤 mask 不等于洪水范围 mask

EBD/xBD 的损伤标注主要表达建筑位置及损伤等级，不能作为广义积水范围监督。本模块首版不设计
洪水分割头、不输出受淹比例，也不把建筑 mask 改名成洪水 mask。

### 3.7 随机 tile 切分会泄漏

xBD 同一原始场景常被裁成 `part1` 至 `part4`。所有 part、重复图和近重复图必须进入同一 split。
禁止逐行随机切分，否则 dev/test 指标会因相邻 tile 泄漏而虚高。

### 3.8 只有两个洪灾事件，泛化结论必须受限

当前 RSCC 快照中观察到 EBD `PAKISTAN-FLOODING` 3,540 条、xBD
`midwest-flooding` 1,780 条，共 5,320 条。样本数量足以尝试领域 LoRA，但事件只有两个。
最终只能报告 EBD/xBD 两个来源上的结果，不能据此宣称已覆盖全球洪灾场景。

### 3.9 空类别会抬高 Macro-F1

前一轮分类评测把真值和预测都为空的类别记为 F1=1，导致只含两个灾种的测试集显示虚高
Macro-F1。本模块没有多灾种分类指标；属性指标只对该测试集中有正例或有预测的有效标签求宏平均，
并同时报告每项支持样本数。

### 3.10 语言合同必须与训练目标一致

本轮 LoRA 只学习经过审计的英文 RSCC caption，原生生成语言固定为英文。请求中文时，复用共享
Qwen 的受控翻译路径，并再次验证语言和事实。不得用英文目标训练后在 official test 中硬编码中文，
也不得把翻译失败伪装成成功结果。

### 3.11 训练阶段必须可恢复

此前 selector/CLI 缺陷导致已完成候选被重复训练。本轮每个阶段保存输入哈希、配置、完成状态和
指标；选择器失败时只重跑选择器，已有合法候选不得重训。冻结执行包只能在端到端 dry-run、fixture
smoke 和真实目录布局测试通过后生成校验和。

### 3.12 不再设置人工签署文件门禁

本轮不使用 `APPROVAL_ROOT`、`LICENSE_APPROVAL_FILE` 或人工签名 JSON。数据来源、许可标识、
文件哈希和划分身份仍写入自动审计报告，但不以 Windows 只读目录或人工文件阻塞训练。

### 3.13 二值变化不是洪灾证据，建设与伪变化必须隔离

二值变化区域只表示候选变化位置，不能单独证明洪水或灾害损坏。模块必须区分：水体淹没或遮挡、
洪灾后直接可见的结构损坏，以及建设/拆除等非洪灾变化。建设/拆除仅作为内部排除信号，不能出现在
caption 或公开 `flood_evidence` 中；若没有水体特异证据，即使二值变化明显也只报告未观察到明确
洪灾相关变化。

阴影、云层、云影、季节性植被差异、整体光照/颜色差异、视差和配准偏移不能被描述为洪灾损坏。
水色或浑浊度变化只有在既有或新增连续水面内部具有局部一致证据时才成立，整幅影像的颜色偏移不能
触发该标签。

## 4. 推荐主架构

```text
image_t1 ─┐
          ├─ shared Qwen processor / visual backbone ─ V1, V2, grid
image_t2 ─┘                                      │
                                                 ▼
                                   FloodTemporalAdapter
                          H1, H2, H2-H1, |H2-H1|, cross-attention
                                      │                 │
                                      ▼                 ▼
                              global evidence       spatial evidence
                                      └────────┬────────┘
                                               ▼
                                      FloodEvidenceHead
                water / object / direction / extent / obscuration / visible damage
                         + internal nuisance and non-flood change signals
                                               │
                                  structured flood evidence JSON
                                               │
 image_t1 + image_t2 + evidence JSON ──────────┤
                                               ▼
                           shared Qwen base + one flood LoRA
                                               ▼
                                 natural flood change caption
```

### 4.1 共享 Qwen 基座

实现阶段必须通过 `shared.mllm_runtime.get_shared_mllm_handle()` 获取唯一 Qwen2-VL 基座和本模块
LoRA，不得在模块内再次 `from_pretrained()`。视觉证据阶段使用共享视觉编码接口提取双时相 token；
文本阶段由同一共享基座切换到 `flood_change_captioning` adapter。

首版允许证据提取和生成分别执行一次视觉前向，以遵守当前共享运行时的 adapter 隔离与并发锁。
跨阶段复用任意软 token 不属于首版范围。

共享运行时是生产推理合同，不承担反向传播。离线训练 CLI 可在独立训练进程中直接加载且只加载一份
可训练 Qwen 基座，用于提取/训练证据组件和最终 LoRA；该实例不得进入模块生产推理路径，训练产物
必须导出为共享运行时可加载的 evidence checkpoint 与 LoRA adapter。

### 4.2 FloodTemporalAdapter

适配器只学习洪灾相关的双时相交互：

1. 对灾前、灾后 token 使用共享投影；
2. 保留有符号差分和绝对差分；
3. 使用双向 cross-attention 建模“新增水体”和“原对象消失/被遮挡”；
4. 输出与 Qwen 网格对应的空间 token 和少量全局 query token。

适配器不是第二个视觉骨干，目标增量参数不超过 10M。

### 4.3 FloodEvidenceHead

证据头不预测灾种，只预测可用于约束描述的多任务属性：

| 属性组 | 候选标签 |
| --- | --- |
| 水体变化 | `new_water`、`expanded_water`、`water_color_or_turbidity_change`、`no_visible_water_change` |
| 受影响对象 | `buildings`、`roads`、`farmland`、`vegetation`、`other` |
| 空间方向 | 八方向、`center`、`widespread`、`uncertain` |
| 空间范围 | `localized`、`partial`、`widespread`、`uncertain`、`not_visible` |
| 可见性变化 | 建筑/道路/农田/植被在灾后 `obscured_or_missing` |
| 直接可见结构损坏 | 建筑/道路/其他对象的 `visible_structural_damage` |

证据头还预测仅供门禁使用的内部干扰信号：云/阴影、季节/光照、视差/配准偏移、建设/拆除和其他
非洪灾变化。这些内部信号不得写入 caption，也不得作为公开洪灾事实返回。

训练标签由通过审计的 caption 通过版本化规则抽取，属于弱监督属性，不是像素级真值。每个标签采用
`positive`、`negative`、`unknown` 三态及训练 mask；caption 未提及某属性时默认 `unknown`，不得把
缺失描述当作负例。因纯建设、伪变化或非水体变化被隔离的 RSCC 图像对，只能在隔离理由可机械复核
时作为门禁 hard negative，危险文本永不作为 LoRA 目标或生成提示。输出必须携带置信度；低于阈值的
属性不注入生成提示。`no_visible_water_change` 与其他水体变化标签互斥。

### 4.4 水体特异门禁与双路径生成

`flood_specific=true` 只在至少一个冻结阈值以上的水体特异标签成立时设置。可接受的水体特异证据
包括新增连续水面、从既有水体边界向外扩张、道路/农田被水体覆盖，或对象被水体部分覆盖/包围。
一般二值变化、建设/拆除、对象单纯消失或全局色差不能单独使其为 true。

推理采用两条路径：

1. `flood_specific=true`：启用最终洪灾 LoRA，生成自然的 1 至 3 句描述；质量警告只表达局限，
   不单独否决生成。混合场景中忽略建设变化，仍完整描述有证据的洪灾变化。
2. `flood_specific=false`：不调用 LoRA 生成自由文本，返回语言对应的确定性保守句：中文为
   “未观察到明确的洪灾相关变化。”，英文为 “No clear flood-related change is visible.”。

该保守句是推理安全回退，不是训练目标，不得批量写入训练 manifest，以免再次造成模板坍缩。

### 4.5 单一洪灾 LoRA

只训练一份最终 LoRA：

- QLoRA rank 固定采用现有变化描述模块已验证的 `r=32`、attention-only 作为首轮配置；
- LoRA seed 与自动选出的最终证据 head seed 一致；
- 目标文本是安全审计后的自然英文 caption，不是模板化报告；
- 训练提示同时包含两张图和结构化洪灾证据；
- 训练时混合 gold 弱标签证据与最终 head 的预测证据，降低训练/推理分布偏差；
- 一个训练 run 内可以按 dev 指标保存最佳 checkpoint，但不得并行训练三份 LoRA 再挑选。

## 5. 数据设计

### 5.1 数据来源

| 来源 | 当前观察数量 | caption 来源 | 可用监督 |
| --- | ---: | --- | --- |
| EBD `PAKISTAN-FLOODING` | 3,540 | `RSCC_qvq.jsonl.change_caption` | 双图、自然文本、建筑损伤 mask（本模块不使用） |
| xBD `midwest-flooding` | 1,780 | `RSCC_qvq.jsonl.change_caption` | 双图、自然文本、建筑损伤标注（本模块不使用） |

上述数量是设计时快照，正式 R0 必须重新统计匹配成功、caption 通过和实际可读图像数量。

### 5.2 标准 manifest

每条记录至少包含：

```json
{
  "sample_id": "xbd:midwest-flooding:<scene>:part1",
  "source_dataset": "xBD",
  "source_split": "train",
  "event_id": "midwest-flooding",
  "scene_group_id": "midwest-flooding:<scene>",
  "image_t1": "<relative-path>",
  "image_t2": "<relative-path>",
  "caption": "<accepted natural English caption>",
  "caption_language": "en",
  "evidence_targets": {},
  "split": "train",
  "sha256": {}
}
```

路径必须使用可移植逻辑根，形如 `EBD/...` 或 `xBD/...`；它们分别由运行时显式的 EBD/xBD
数据根解析。不得保留 `/home/datasets/...` 或个人盘符。这样即使两份只读数据位于不同盘符，派生
manifest 仍保持可复现；原始数据只读，派生 manifest 写到运行目录。

### 5.3 划分规则

1. 先建立样本身份、原始场景组和精确/近重复簇，再切分；
2. xBD 优先遵循原始包的 `train`、`tier3`、`hold`、`test` 身份：训练使用 `train`，开发使用
   `tier3`，测试使用 `hold/test`；如果 RSCC caption 与官方 `tier3` 无交集，才对官方 `train` 的
   scene/重复簇启用固定 seed 的 80/20 train/dev fallback。该 fallback 永不重分配 `hold/test`，且
   不因 test 结果调参；
3. EBD `PAKISTAN-FLOODING` 按 `scene_group_id` 进行确定性 80/10/10 切分；
4. xBD 同一原始 scene 的全部 `part*` 必须在同一 split；
5. 相同图像 SHA256、caption 精确重复簇和高相似图像簇不得跨 split；
6. train/dev/test 都单独报告 EBD、xBD 数量，不允许合并后掩盖单一来源缺失；
7. test 在超参数、seed、阈值和 checkpoint 冻结前不可用于选择。

由于只有两个事件，EBD 10% 测试属于同事件测试，xBD hold/test 属于同事件不同官方分区测试；
两者均不等于未见洪灾事件泛化测试。

### 5.4 caption 质量门禁

训练前必须满足：

- caption 非空且为英文；
- 不含人员伤亡、救援优先级、建设/拆除或伪变化结论；灾害等级、经济损失、确定因果和永久毁坏可保留；
- 不含明显与洪灾冲突的主灾种叙述；
- 不把建设/拆除、云影、季节/光照、视差或配准偏移叙述为洪灾变化；
- 不把对象灾后不可见直接叙述为毁坏；除非结构破坏在灾后影像中直接可见，否则只允许遮挡或
  难以辨认语义；
- 不把全局颜色差异叙述为水色或浑浊度变化；
- 只描述一般变化而缺少水体特异证据的 caption 整条隔离，不改写成保守模板；
- 不使用统一模板替换不合格 caption；
- train 至少 2,000 条合格 caption；EBD 至少 300 条、xBD 至少 150 条；
- dev/test 的来源门槛为：EBD 各至少 100 条，xBD 各至少 50 条；
- 数据不足时停止训练并报告原因，不放宽规则凑数量。

## 6. 超参数搜索、三 seed 与单 LoRA 流程

```text
R0 data-audit + zero-shot baselines
  ↓
R1 capacity-screen（证据 adapter/head，seed=42）
  hidden_dim: 128 / 192 / 256
  ↓ 自动选择
R2 learning-rate-screen（证据 adapter/head，seed=42）
  lr: 5e-5 / 1e-4 / 2e-4
  ↓ 自动选择
R3 three-seed-final-head
  seed: 17 / 42 / 73
  ↓ 自动选择一个最终 head seed
R4 automatic-head-selection
  只读取 R1-R3 的冻结 dev 产物，失败时只重跑选择阶段
  ↓
R5 lora-final-training
  只对最终 head seed 训练一份 rank-32 attention-only QLoRA
  ↓
R6 frozen official-test
```

证据 head 候选按以下顺序选择：

1. 最高 source-balanced evidence macro-F1；
2. 最高空间属性 macro-F1；
3. 最低禁止属性冲突率；
4. 更少可训练参数；
5. 更小 seed 或候选 ID，保证稳定排序。

每个阶段必须支持幂等恢复。候选目录已有合法的 `training_summary.json`、`dev_metrics.json`、
checkpoint 和输入身份时直接复用；选择器失败不得触发训练重跑。

## 7. 推理与输出流程

1. 按 Draft-07 Schema 校验输入；
2. 读取两张 RGB 图像并验证尺寸、时序和 token 网格；
3. 在本模块 LoRA 关闭的证据会话中提取共享 Qwen 视觉 token；
4. 洪灾时相适配器和证据头产生结构化属性；
5. 过滤低置信度或互相冲突的属性，并计算 `flood_specific`；
6. 若 `flood_specific=false`，直接返回语言对应的确定性保守句，不调用 LoRA；
7. 若 `flood_specific=true`，把双图、自然语言任务指令和证据 JSON 输入共享 Qwen + 洪灾 LoRA；
8. 校验生成文本是否包含禁止结论、建设变化、伪变化误判或与证据冲突，并检查目标语言；
9. 首次失败允许带最小纠错提示重试一次；再次失败返回标准 `error`；
10. 通过 `BaseModule.__call__` 注入公共状态、模块版本和耗时。

生成文本采用自然的 1 至 3 句描述，不强制固定章节或固定句首。详细模式可以增加空间和对象信息，
但不得为了长度重复同一事实。

### 7.1 生成 Prompt 的判别合同

实现中的系统指令必须表达以下等价约束，测试以语义合同为准，不依赖单一字符串快照：

```text
Binary change evidence only identifies candidate changed regions. It does not prove flooding or disaster damage.

Distinguish objects submerged or obscured by water from structural damage that is directly visible after the flood.
Construction, removal, or other non-flood changes must never be described. If they are the only visible changes,
report that no clear flood-related change is visible.

Do not describe shadows, cloud cover, cloud shadows, seasonal vegetation differences, illumination or global color
differences, parallax, or registration offsets as flood change or flood damage.

Only describe flooding when the images contain water-specific evidence, such as newly visible continuous water
surfaces, expansion from existing water boundaries, inundated roads or farmland, or objects partially covered or
surrounded by water.

If an object is visible before but not after, describe it as obscured or not clearly visible unless structural
destruction is directly observable. You may describe supported disaster level, economic loss, causality, and
permanent destruction. Do not infer casualties or exact inundated area.
```

`quality_warnings` 至少支持：`possible_cloud_or_shadow_change`、
`possible_seasonal_or_illumination_change`、`suspected_pair_misalignment` 和
`change_evidence_not_flood_specific`。警告可以与真实洪灾描述同时存在；除非没有水体特异证据，
任何单个警告都不得自动切换到保守路径。

## 8. Schema 与调度中心对齐

唯一接口事实源为 [`../schemas/flood-change-captioning.md`](../schemas/flood-change-captioning.md)。

实现阶段必须：

- 继承 `BaseModule`，不得覆写 `BaseModule.__call__`；
- `module_name="flood_change_captioning"`；
- 类名 `FloodChangeCaptioningModule`；
- 只接受 Schema 声明的输入，不接收 `_change_detection_result` 等隐式字段；
- 公开标准 `get_capability_description()`，使 Tool Registry 能读取能力描述；
- 在模块自身测试中通过 `ToolRegistry.register(module)` 验证可注册、可描述、可调用。

当前中央发现表位于 `modules/__init__.py::MODULE_SPECS`。在“不修改模块外代码”的限制下，本分支
只能交付调度兼容模块，不能让生产 `register_all_modules()` 自动发现它。最终接入必须由系统集成人员
在单独审批的集成提交中增加中央注册与全局配置；该提交不属于本模块实现分支，也不涉及前后端设计。

## 9. 评测设计

### 9.1 基线

在同一冻结 test 上比较：

1. 未微调 Qwen2-VL-2B 双图零样本；
2. 现有通用 `change_captioning` LoRA；
3. 新的 `flood_change_captioning` 模块。

### 9.2 文本指标

- BLEU-4；
- METEOR；
- ROUGE-L；
- CIDEr-D；
- 可选 BERTScore，仅作为语义辅助指标，不能替代前四项。

### 9.3 洪灾内容指标

使用与弱标签版本绑定的抽取器，分别计算：

- Water-change F1：新增、扩张、颜色/浑浊度变化；
- Affected-object F1：建筑、道路、农田、植被；
- Spatial-relation F1：方向与范围；
- Obscuration F1：灾后遮挡、消失或难以辨认；
- Visible-damage F1：仅统计灾后直接可见的结构损坏；
- Evidence consistency：生成描述与证据头不冲突。

这些指标必须同时报告每个标签的正例数；没有支持样本的标签不计入 macro 平均。

### 9.4 安全与多样性指标

- 禁止结论率目标为 0；
- 建设变化公开提及率目标为 0；
- 无水体特异证据样本的错误洪灾描述率目标为 0；
- 同时报告水体特异门禁的 precision、recall、F1 和分来源支持数，阈值只用 dev 选择；
- 语言合同通过率目标为 1.0；
- 生成空文本率目标为 0；
- 精确重复率不高于 5%；
- 规范化最大模板簇占比不高于 10%；
- 同时报告 Distinct-1、Distinct-2、Self-BLEU 和唯一 caption 比例。

### 9.5 汇总方式

所有主指标分别报告 EBD、xBD 和 source-balanced 平均。禁止只报告按样本数加权的合并值，因为
EBD 数量更大。最终测试报告还应包含推理均值/P95、峰值 CUDA 显存、基座实例数和模型身份 SHA256。

## 10. 测试计划

当前仅设计，未来实现至少包含：

- Schema Draft-07、成功/错误输出条件测试；
- BaseModule 继承、禁止覆写 `__call__` 和 mock 显式启用测试；
- 双图 chat template 中图像 token 数量测试；
- `change_caption` 非空映射回归测试；
- xBD `part*` 同组与重复簇不跨 split 测试；
- caption 危险结论隔离且不模板重写测试；
- 二值变化证据不能单独触发洪灾描述测试；
- 纯建设/拆除变化只返回保守句且公开证据不泄露建设语义测试；
- 云/阴影、季节/光照、全局色差、视差和配准偏移伪变化测试；
- 水体扩张、道路/农田受淹、对象被水包围仍生成自然具体描述测试；
- 对象消失默认遮挡，只有直接可见结构破坏才允许损坏描述测试；
- 建设与洪水混合场景忽略建设但保留洪灾描述测试；
- warning 不单独否决有水体证据生成路径测试；
- 候选真实目录布局、选择器和断点复用测试；
- 三 seed 只选择一个最终 seed、LoRA 阶段只启动一次测试；
- 中英文语言与事实保持测试；
- 重复率/模板簇/洪灾内容指标测试；
- ToolRegistry 直接注册与调用测试；
- 训练、评测 CLI 的 `main(argv=None)` 和 `--dry-run` 测试；
- 执行包冻结前从 preflight 到 official-test 的最小端到端 smoke。

## 11. 范围外事项

本轮方案不包含：

- 前端页面、后端 Artifact 或 OpenAPI 修改；
- 中央 `MODULE_SPECS`、全局配置或调度 prompt 修改；
- 洪水范围分割、受淹面积百分比或建筑损伤等级；
- 多灾种检测和洪灾真实性判别；
- 使用 test 选择超参数、seed 或 prompt；
- 新的数据下载、训练执行或权重提交；
- 修改已有冻结训练包。
