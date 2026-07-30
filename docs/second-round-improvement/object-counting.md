# object_counting 第二轮最佳有效改进策略报告

> 日期：2026-07-12
> 状态：**已执行的历史策略**。distill seed17 已获批准并部署，distill seed73 保留为
> fallback；当前结果见 `docs/second-round-evaluation/object_counting/`。
> 适用范围：`modules/object_counting/**`
> 核心原则：监督主线与教师蒸馏均进入第二轮；先确定学生结构和监督配方，再进行同结构、同划分、同种子的蒸馏对照；最终部署只选择固定验证协议下指标更优的 checkpoint。

## 1. 结论摘要

第二轮不应只增加 epoch，也不应再次把教师伪标签直接追加到已有完整人工框的同一批图像中。当前最有力的改进路线是：

1. 固定数据划分、完整验证口径和分层误差报告，消除第一轮小样本、完整 val、best/final 指标混用问题。
2. 将 478,280 参数的单尺度 `TinyObjectDetector` 升级为仍低于 20M 参数目标的轻量多尺度检测器，优先补足 stride 8/16/32 特征和小目标能力。
3. 使用类别平衡、真正的图像级计数一致性损失和检测损失升级，处理 27 类长尾与“检测损失不等于精确计数目标”的问题。
4. 以代码动态增强为主，原始数据集保持只读；VRSBench 是监督训练主数据，MME-RealWorld 只作为隔离的高分辨率外部压力评测。
5. 先完成监督候选的系统化受控搜索和 3-seed 复现，再以同一学生结构开展第二轮蒸馏；蒸馏采用教师输出/特征辅助，人工 hard label 永远优先。
6. 教师首轮审计顺序为 LAE-DINO broad checkpoint、OrientedFormer DIOR-R + DOTA-v2 双 checkpoint、第一轮 YOLOv8x-OBB 对照。最终教师由固定 VRSBench GT 审计决定，不由论文榜单决定。

MME-RealWorld 的论文 Counting 分数和 VRSBench 的 Quantity 分数属于 MLLM/VQA 评测，不等同于专用全图检测器的 Accuracy、MAE、RMSE，也不能据此直接选择检测教师。

## 2. 当前事实基线

### 2.1 第一轮结果

| 方案 | Accuracy | MAE | RMSE | 结论 |
| --- | ---: | ---: | ---: | --- |
| 监督 baseline | 22.8% | 1.09 | 1.42 | 当前部署候选 |
| YOLOv8x-OBB 伪标签/蒸馏 | 21.3% | 2.21 | 4.12 | 保留为创新对照，不部署 |

2026-07-10 的 200 个真实权重样本得到 Accuracy 25.5%、MAE 1.045、RMSE 1.4265、Precision 25.3%、Recall 21.4%。该 Accuracy 是严格的 `prediction_count == ground_truth_count`，不是检测 mAP；所以 MAE 约为 1 时 Accuracy 仍可能较低。

第一轮记录存在必须在第二轮消除的口径问题：

- 200 样本是真实推理子集，不能替代完整 val。
- 第一轮训练日志中的完整 val 按“图像-存在类别”计数，共 11,226 个样本；默认 checkpoint 元数据对应 epoch 68，Accuracy 约 22.83%。
- 交付摘要曾把不同 epoch 的 Accuracy、MAE、RMSE混合写入同一对比表。第二轮必须按同一个 checkpoint 报告全部指标。
- 方案编写时的第一轮 checkpoint `modules/object_counting/weights/object_detector_best.pth`
  已真实存在；模型 state dict 约 0.48M 参数，5.5 MiB checkpoint 还包含优化器等训练状态，
  不能把 checkpoint 文件大小直接当部署参数大小。

### 2.2 已核验的结构与数据问题

1. 当前学生是单尺度 40x40 网格检测器，没有 FPN/PAN 或 stride 8 小目标检测头。
2. 当前 `count_loss` 只约束正样本网格的 objectness，不是“预测总数与真实总数”的全局计数损失。
3. VRSBench 项目标签实际为 27 类，而部分旧文档写成 26 类。
4. 类别极度长尾。训练集 `vehicle=13,034`，而 `helipad=45`；验证集 `vehicle=4,541`，而 `container-crane=12`、`helipad=1`。
5. 原图抽样均为 512x512；当前放大到 640x640 后，验证标注约 5.7% 的目标短边仍小于 16 像素，约 23.2% 小于 32 像素。
6. 单网格覆盖多个目标的实现确有结构风险，但训练集实际只影响约 0.163% 标注，同类碰撞约 0.006%，不是当前低指标的主因。
7. 推理固定使用 `min_confidence=0.3`、NMS IoU 0.5。真实样本同时存在漏检、错误定位与重复检出，说明需要校准，但单独调阈值不足以解决根因。
8. 第一轮蒸馏把同一张已有 hard label 的图像以 pseudo record 再追加一次；hard/pseudo 目标没有匹配、融合或冲突处理，更接近带噪重复监督，而不是理想知识蒸馏。

## 3. 对问题的逐点回答

### 3.1 问题 0：MME-RealWorld 是否比 VRSBench 更适合训练

结论：**不适合替代，也不应在当前第二轮与 VRSBench 直接混合训练。**

| 项目 | VRSBench | MME-RealWorld RS |
| --- | --- | --- |
| 数据定位 | 可训练、可评测的遥感视觉语言数据 | 高分辨率 MLLM benchmark |
| RS 规模 | 29,614 图；项目本地 train 20,264、val 9,350 | 1,298 张 RS 图、3,738 个 QA |
| Counting 形式 | 项目可从 DOTA-v2/DIOR 来源框构造 27 类检测计数监督；另有 6,374 个 Quantity VQA 测试题 | 五选一 QA，RS 包含 counting/color/position |
| 逐实例框 | 有，当前检测学生可直接训练 | Counting QA 不提供本项目所需的 27 类逐实例框 |
| 图像尺度 | 本地主要为 512x512 | 高分辨率，论文描述部分 RS 图超过 5000x5000 |
| 许可/用途 | 文本 CC-BY-4.0；DOTA 来源图仅学术使用 | 仅限学术研究，并限制未经许可的修改和再分发 |
| 当前最佳用途 | 监督训练主数据 | 隔离的高分辨率外部压力评测 |

MME-RealWorld 的高分辨率场景确实能暴露小目标和密集计数问题，但它没有官方训练/测试隔离协议供本项目安全调参，也没有当前检测器所需的逐实例框。把 benchmark 答案用于训练会造成评测污染；把 QA 选项映射成 count-only 标签也无法训练当前检测框输出。

当前数据策略应为：

- VRSBench hard boxes：第二轮监督和蒸馏的共同主数据。
- MME-RealWorld：最终候选冻结后才运行的外部压力测试；不得用于阈值、超参或 checkpoint 选择。
- 若未来获得作者书面许可、独立训练划分和可确认的精确数值标签，可研究 count-only 辅助头；这不属于当前第二轮主方案。
- 不把“同时使用两个数据集”称作数据增强。多数据集训练和动态像素/几何增强是两件不同的事。

主要来源：[VRSBench 官方仓库](https://github.com/lx709/VRSBench)、[VRSBench 论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/05b7f821234f66b78f99e7803fffa78a-Paper-Datasets_and_Benchmarks_Track.pdf)、[MME-RealWorld 官方仓库与许可](https://github.com/MME-Benchmarks/MME-RealWorld)、[MME-RealWorld 论文](https://arxiv.org/abs/2408.13257)。

### 3.2 问题 1：本地四篇原始论文的作用

本报告已使用本地 VRSBench 与 MME-RealWorld 原始论文核验任务定义和榜单：

- VRSBench Quantity 最佳 baseline 是 Mini-Gemini 58.8%，但它回答开放式 VQA，不输出全图 27 类实例框。
- MME-RealWorld RS 的 Count 最佳论文结果约为 SliME-8B 28.63%，但它回答五选一问题，同样不是检测教师。
- 因此，数据集论文榜单可以指导高分辨率感知和 VQA 压力测试，不能直接用来替代检测器教师选型。

后续若使用外部数据或教师，必须继续从本地论文/作者仓库核对源数据重叠、类别定义、许可证和权重可得性。

### 3.3 问题 2：蒸馏是否等监督 baseline 完成后再启动

正式训练应有依赖顺序，但工程准备可以并行：

1. 先确定第二轮学生结构、损失、增强与监督超参。
2. 监督 top-2 候选完成 3-seed，确定监督 baseline v2。
3. 同时可以提前完成教师下载、独立环境 smoke、类别映射和 GT 质量审计。
4. 只有学生结构和教师质量均通过门禁后，才启动正式蒸馏搜索。

原因是公平性：若监督和蒸馏使用不同学生结构、不同增强或不同搜索预算，就无法证明提升来自知识蒸馏。

### 3.4 问题 3：监督与蒸馏都进入第二轮是否合适

合适，且建议纳入完整第二轮，但不是无条件同时消耗相同训练预算：

- 监督路线是生产主线和学生能力上限的基础。
- 蒸馏路线是创新主线，必须保留，即使最终仍弱于监督模型也如实交付对比证据。
- 教师若在固定 GT 审计中不优于学生，停止正式蒸馏，保留“教师域偏差/类别覆盖不足”的负结果；不为完成形式而训练 300 epoch。
- 最终部署仍以固定完整验证集更优者为准，不能因“蒸馏更有创新性”而选择更差权重。

### 3.5 问题 4：两种方案是否共用训练代码

当前两种方案已经共用：

- `modules/object_counting/scripts/train.py`
- `modules/object_counting/src/training.py::train_detector()`
- `modules/object_counting/src/model.py::TinyObjectDetector`
- `modules/object_counting/src/data.py` 的 hard/pseudo manifest 加载

第二轮应继续采用**一个训练框架、两个模式配置、不同输出目录**，不复制两套训练循环。建议形成：

- `mode=supervised`：只加载 hard labels。
- `mode=distillation`：加载同一 hard batch，并附加 teacher logits/boxes/features；hard label 永远优先。
- 教师在独立环境离线运行，输出标准、带 SHA256 和教师元数据的只读缓存；教师不进入最终部署。

现有共用代码需要解决的问题：

1. `teacher.enabled`、`teacher.pseudo_manifest` 配置与训练 CLI 尚未形成单一事实源。
2. `prepare_data.py` 只支持 `ultralytics_obb`，更换教师需要标准 adapter 或统一 JSONL 转换器。
3. `merge_manifests()` 直接追加 hard/pseudo 记录，未按 image id 对齐。
4. pseudo 框不会与 GT 做 IoU 匹配、去重或冲突过滤。
5. `hard_label_weight` 与 `distill_weight` 只是样本级权重，缺少教师 logits/特征蒸馏。
6. 当前 `count_loss_weight` 对应的损失不是图像级 count consistency；修正前不应大量搜索该参数。
7. DOTA 类别含 `small-vehicle`/`large-vehicle`，当前别名表未完整映射到 `vehicle`，可能过滤车辆教师框。

### 3.6 问题 5：教师模型是否可以更换

可以，而且应该重新选型。教师只在离线训练阶段使用，不受最终学生 20M 参数目标约束，但必须满足：开源代码、可下载权重、许可可接受、能够输出框和置信度、类别能覆盖或映射到项目 27 类、在固定 VRSBench GT 审计上真实优于第一轮教师。

| 分级 | 候选 | 权重与许可 | 类别/任务适配 | 当前结论 |
| --- | --- | --- | --- | --- |
| A | LAE-DINO Swin-T broad | 官方权重；模型页标注 MIT | 遥感开放词汇 HBB，可用 27 类文本词表 | 首选审计对象 |
| A- | OrientedFormer DIOR-R + DOTA-v2 | 官方双 checkpoint；代码 Apache-2.0 | 两套封闭类别并集可覆盖 27 类，OBB 可转 HBB | 稳健备选 |
| B+ | RTMDet-R | 官方 DOTA checkpoint；Apache-2.0 | 多尺度 OBB，DOTA 子集覆盖 | DOTA 子集专家/结构参考 |
| B | DINO / Grounding DINO | 官方权重；Apache-2.0 | HBB/开放词汇，但遥感域弱于 LAE-DINO | 对照候选 |
| B- | Ultralytics YOLO OBB | 官方 DOTA 权重；AGPL/Enterprise 双许可 | 当前 adapter 直接兼容，但仅覆盖 DOTA 子集 | 保留第一轮对照 |
| 不采用 | VRSBench/MME 榜单 MLLM | 部分有开源权重 | 输出文本答案或单目标 grounding，不输出全图 27 类检测框 | 不作为伪框教师 |
| 暂缓 | RSOC 密度计数模型 | 仅 4 类，且部分官方仓库无可下载 checkpoint | 输出密度图/总数，不输出 27 类框 | 未来 count-only 研究路线 |

推荐教师审计顺序：

1. LAE-DINO broad checkpoint。
2. OrientedFormer DIOR-R Swin-T + DOTA-v2 R50 双 checkpoint。
3. 第一轮 YOLOv8x-OBB，作为固定对照。

LAE-DINO 的优势是单模型开放词汇和遥感域预训练；风险是官方环境较旧、依赖较重，单卡 4090 可行性必须 smoke。OrientedFormer 的优势是 OBB 和明确的 DIOR-R/DOTA-v2 权重；风险是双教师融合、别名映射和两次推理成本。

主要来源：[LAE-DINO 官方模型页、权重和 MIT 标注](https://huggingface.co/jaychempan/LAE-DINO)、[LAE-DINO 论文](https://arxiv.org/abs/2408.09110)、[OrientedFormer 官方仓库和 Apache-2.0](https://github.com/wokaikaixinxin/OrientedFormer)、[OrientedFormer 官方权重](https://huggingface.co/wokaikaixinxin/OrientedFormer/tree/main)、[RTMDet-R 官方模型表](https://github.com/open-mmlab/mmyolo/blob/main/configs/rtmdet/README.md)、[Grounding DINO 官方仓库](https://github.com/IDEA-Research/GroundingDINO)、[Ultralytics OBB 官方文档](https://docs.ultralytics.com/tasks/obb/)。

教师正式入选门禁：在固定、不可参与教师调参的 VRSBench GT 审计清单上，回传 27 类映射、逐类 P/R/F1、exact-count Accuracy、MAE、RMSE、小目标召回、空图假阳性、耗时/显存、权重 SHA256 和许可证记录。未通过门禁不得生成正式蒸馏缓存。

### 3.7 问题 6：是否系统化超参搜索

可以，且必须采用与 visual_grounding 相同思想的受控搜索，但不能把所有参数做笛卡尔积穷举。正确顺序是“先结构与目标函数，再监督超参，再蒸馏权重，最后 3-seed”。

监督建议搜索空间：

| 参数 | 第一阶段候选 | 说明 |
| --- | --- | --- |
| max epochs | 80、120；early stopping patience 15 | epoch 是上限，不保证跑满 |
| batch size | 16、32 | 维持相同有效 batch；必要时梯度累积 |
| learning rate | 3e-4、6e-4、1e-3 | 与有效 batch 联动，不单独盲搜 |
| precision | BF16 主筛选；FP32 对 top-1 做等价验证 | 4090 优先 BF16；FP16 仅兼容对照 |
| weight decay | 1e-4、5e-4 | 只在结构和 LR 稳定后比较 |
| confidence/NMS | 训练后在 dev 受控扫描 | 不需要重新训练；优先逐类阈值 |

蒸馏建议搜索空间：

| 参数 | 第一阶段候选 | 说明 |
| --- | --- | --- |
| hard-label-weight | 固定 1.0 | hard label 是锚点，首轮不建议自由漂移 |
| distill-weight | 0.1、0.25、0.5 | 先做输出蒸馏；教师质量差时不得靠增权重补救 |
| corrected count-loss-weight | 0.05、0.1、0.2 | 仅在实现真正图像级计数损失后搜索 |
| max epochs | 80、120 + early stopping | 与监督候选相同 |
| batch size | 16、32 | 与监督保持相同有效 batch |
| precision | BF16 主筛选，top-1 做 FP32/FP16 兼容验证 | 教师离线缓存时学生训练不需加载教师 |

不建议把 precision 当成主要精度旋钮。precision 和 batch size 首先决定稳定性、吞吐和显存；学习率、结构、损失和数据平衡才是主要精度变量。

## 4. 第二轮最佳有效改进方案

以下项目是一个完整方案，第二轮应全部实施，不是任选菜单。

### P0：固定数据、评测与证据协议

1. 按图像 ID 从官方 train 固定划分 train/dev，`split_seed=42`；同图不同类别不得跨集合。
2. `augmentation_seed=42`；模型最终复现使用 3 个独立 model seed。
3. 官方 val 不参与持续超参搜索，只用于阶段冻结后的正式复核。
4. 保存 manifest 样本数、类别分布、目标数分桶、目标尺度分桶、空图数、跳过原因和 SHA256。
5. 评测同时报告：Accuracy、MAE、RMSE、Precision、Recall、F1、signed error、逐类指标、按 GT count 和目标尺度分层指标。
6. checkpoint 选择使用同一候选的联合指标；默认按 Accuracy 优先、MAE 和 RMSE 依次打破平局，同时保留 Pareto top-k。

### P1：轻量多尺度学生结构

将单尺度 head 升级为轻量 FPN/PAN 或等价的多尺度融合结构：

- stride 8：负责小目标。
- stride 16：负责主流尺度。
- stride 32：负责大型场景目标。
- 使用解耦的 box/objectness/class head，避免所有任务共享最后一层的冲突。
- 保留 HBB 作为学生输出，避免第二轮同时引入 OBB 部署复杂度；教师 OBB 可在离线阶段转 HBB。
- 宽度优先评估 48/64 或等价 3M-10M 参数配置，最终部署参数目标 `<=20M`、上限 `<=30M`。

当前 width=24 仅 478,280 参数；即使加入多尺度 neck/head，仍有足够资源预算。扩大结构必须同时报告纯 state dict 大小、推理 P95、峰值显存和吞吐。

### P2：损失函数与计数目标升级

1. box：Smooth L1 升级为 IoU/CIoU/GIoU 类定位损失，并保留数值稳定保护。
2. objectness：使用 focal/varifocal 类难例加权或等价机制，减轻背景和易负样本支配。
3. class：引入有效样本数权重或 class-balanced focal loss，限制极端稀有类权重上限。
4. count：实现图像-类别级可微预期计数，并与 GT count 使用 Huber/L1 约束；不能继续把正格 objectness L1 称为 count consistency。
5. 多尺度分配：同一 GT 只能由明确规则分配到一个或受控多个尺度，避免重复计数。

### P3：只读数据增强与长尾处理

原始数据集保持只读，增强在 Dataset/DataLoader 中动态完成，所有随机性由 `augmentation_seed` 控制：

- 必做：水平翻转、垂直翻转、90 度旋转，并同步变换 bbox。
- 必做：轻度亮度、对比度、饱和度、模糊、噪声和压缩扰动。
- 必做：class-aware image sampler 或受控重采样，提升稀有类曝光；不得简单复制文件到原数据集。
- 受控：尺度抖动和平移；裁剪后必须重算框和 count，边界框截断规则要有测试。
- 消融后决定：Mosaic/MixUp。它们会改变每图计数语义和边界目标，不作为默认无条件增强。
- 保留空图/负类样本，用于校准假阳性；正式评测仍需区分“目标存在的图像-类别对”和负查询。

VRSBench 基于 DOTA-v2 与 DIOR。若未来加入这两个来源的额外训练数据，必须先做图像 SHA256/感知哈希去重，防止把 VRSBench val 源图泄漏到训练；这条路线当前暂缓。

### P4：后处理与计数校准

在固定 dev 上对每个监督候选进行零重训校准：

- 全局 confidence 与 NMS IoU 粗筛。
- 对样本充足类别做逐类 confidence 校准；极稀有类使用共享/收缩阈值，避免过拟合。
- 分析 pre-NMS、post-NMS 与最终 count，区分漏检、重复框和类别混淆。
- 检查 `max_detections` 是否高于数据真实上限。
- 固化选择规则和完整扫描表；不得只保存最优数字。

### P5：监督主线受控搜索与 3-seed 正式训练

阶段顺序：

1. 使用第一轮 checkpoint 做阈值扫描，量化“仅校准”的收益上限。
2. 单 seed 完成结构、损失、增强的逐项消融，其他条件保持不变。
3. 在冻结结构上搜索 LR/有效 batch/epoch 上限。
4. 监督 top-2 各运行 3 个 model seed，报告均值、标准差、最差 seed 和资源数据。
5. 选出监督 baseline v2，冻结其学生结构、数据清单和增强配方。

### P6：教师审计与第二轮蒸馏

1. 教师使用独立环境，不污染 StarVision 主环境；先做 8-16 图 smoke，再跑固定 GT 审计。
2. 为 LAE-DINO、OrientedFormer 和 YOLOv8x-OBB 建立统一 teacher manifest schema，记录教师名、版本、checkpoint SHA256、原始类别、映射类别、框、置信度和推理配置。
3. 对已有 hard label 的图像：以 GT 为主，通过 IoU/类别匹配蒸馏 teacher objectness/class/box 分布；未匹配教师框默认不作为新 hard target。
4. 仅对真正无标签且许可证、数据隔离均合格的数据使用伪标签；当前不使用 MME-RealWorld 生成训练伪标签。
5. 输出蒸馏先于特征蒸馏。若教师和学生 neck 层能可靠对齐，再增加带投影层的 feature loss，并单独做消融。
6. 在与监督 baseline v2 完全相同的学生结构、划分、增强和 seed 下搜索蒸馏权重。
7. 蒸馏 top-1 运行 3 seed，与监督 top-1 做配对比较；最终权重仍按验证集表现选择。

### P7：正式交付与资源门禁

每个正式候选必须保存但不提交 Git：

- best/last checkpoint；部署 checkpoint 只含必要权重和模型元数据。
- 完整训练日志、配置快照、Git commit、环境锁定信息。
- train/dev/val manifest SHA256 与数据统计。
- 每 seed 全量指标、逐类/尺度/计数分层指标和预测摘要。
- 推理平均/P50/P95、吞吐、CUDA 峰值和 `nvidia-smi` 采样。
- 教师模型来源、许可证、权重 SHA256、类别映射和教师质量审计。
- 监督 vs 蒸馏对比表，以及蒸馏是否入选部署的明确理由。

训练中出现代码逻辑、shape、Schema、参数或 checkpoint 不匹配时立即停止，保留命令、traceback、Git 状态和日志；不得在训练机临时修改代码后继续把产物当正式结果。

## 5. 阶段门禁与停止条件

### 阶段 A：工程与数据验证

通过条件：模块测试、dry-run、真实小样本训练、完整 manifest 统计、增强 bbox 单元测试、非 mock checkpoint 加载全部通过。

### 阶段 B：监督筛选

通过条件：候选在固定 dev 上同时改善 Accuracy 与 MAE/RMSE，且分层结果未以牺牲大量稀有类或小目标为代价。只改善 200 样本子集不算通过。

### 阶段 C：教师审计

通过条件：教师在目标类别上的质量真实优于学生或能提供可靠软分布；类别映射完整、许可清晰、推理可复现。否则停止蒸馏正式训练并记录负结果。

### 阶段 D：3-seed 与完整 val

通过条件：固定配方的 3-seed 均完成，指标改善不是单 seed 偶然；最后才运行官方完整 val。第一轮 200 样本仅用于可比性复测。

项目长期目标仍是 Accuracy >85%、MAE <1.5、RMSE <3.0，但第一轮 Accuracy 约 22.8%，不能用不现实的单轮硬门槛替代科学选型。第二轮正式候选至少应在同口径完整验证上稳定超过第一轮监督 checkpoint，并报告相对提升、绝对提升和资源增量。

## 6. 暂缓但已论证的升级路线

1. **MME-RealWorld count-only 辅助训练**：需要作者许可、独立训练划分、精确数值标签解析和与最终评测隔离，当前暂缓。
2. **独立密度图计数分支**：RSOC 类方法适合高密 vehicle/ship/building，但当前只有少数类别且与 27 类检测框接口不一致；可作为未来高密场景专家，不纳入第二轮主干。
3. **学生 OBB 部署**：可改善旋转目标定位，但需要修改训练标签、解码、NMS、Schema 兼容输出和资源评测；当前教师内部可用 OBB，学生仍以 HBB 为主。
4. **DOTA/DIOR 外部监督联合训练**：可能提升类别数据量，但 VRSBench 来源重叠带来泄漏风险；未完成哈希去重和许可审计前不得启用。
5. **切片/SAHI 推理**：MME 高分辨率场景可能受益，但当前 VRSBench 原图主要为 512x512；仅在最终高分辨率压力测试证明必要时启用，并处理跨片重复计数。

## 7. 最终决策

第二轮采用“双路线、先监督后蒸馏、同学生公平对照”的完整方案：

- 监督 baseline v2：VRSBench hard boxes + 多尺度轻量学生 + 长尾/增强 + 真正计数损失 + 系统化搜索。
- 蒸馏 v2：沿用监督选定的学生和数据配方，优先审计 LAE-DINO，备选 OrientedFormer 双教师；采用 hard-label anchored output/feature distillation，不再直接追加同图全量伪标签。
- MME-RealWorld：只做最终高分辨率外部压力评测，不参与训练或调参。
- 部署选择：监督和蒸馏谁在固定完整验证集与资源门禁下更优，就选择谁；无论结果如何，保留完整教师使用与蒸馏对比证据。

## 9. 2026-07-12 工程落地状态

本报告中的工程主线已在 `modules/object_counting/` 落地：stride 8/16/32 轻量 FPN、面积路由检测损失、对数尺度全局计数损失、动态几何/光度增强、类别均衡采样、固定 train/dev manifest、负查询、逐类阈值校准、早停与资源证据、hard-label anchored 教师输出蒸馏、教师 provenance/质量门禁、通用外部教师 manifest 导入，以及 MME-RealWorld post-selection 压力评测入口。

真实 VRSBench 16-train/8-val、1 epoch BF16 smoke 已在本地 RTX 5060 跑通。修复计数损失初始尺度并统一训练/部署计数口径后，训练总 loss 从 424.85 降至 5.84，count loss 从 2101.56 降至 7.13；模型参数量 1,350,264，checkpoint 16,283,639 字节，峰值 CUDA 显存 245.17 MiB。该 smoke 只证明链路和数值尺度，不是第二轮指标。

方案冻结时默认生产路径 `modules/object_counting/weights/object_detector.pth` 尚未落位，本机仅有
第一轮 `object_detector_best.pth`，因此当时不得宣称默认生产推理可用。随后受控训练、候选审批、
默认路径替换和真实验收已经完成；当前结论以本文顶部链接为准。
