# visual_grounding 第二轮改进策略报告

> 日期：2026-07-11
> 状态：**已执行的历史策略**。seed3407 best-mean-IoU 已获批准并部署；当前结果见
> `docs/second-round-evaluation/visual_grounding/`。
> 适用范围：`modules/visual_grounding/**`

## 1. 结论摘要

第一轮证明了真实链路可运行，但当前瓶颈不是单一的 epoch 不足。优先级最高的三个问题是：

1. Qwen2-VL 视觉塔原始 1536 维特征被固定的 `adaptive_avg_pool1d` 压到 1024 维；这是不可学习的通道压缩，可能损失语义。
2. 文本侧使用 4096 桶哈希词 ID、随机初始化 embedding 和词均值池化，不保留词序，也没有预训练语言语义；这会直接限制相对位置、属性和多实例消歧。
3. 当前模型把全部视觉 token 汇聚成一个向量后直接回归单框，缺少多尺度特征、显式空间热图监督和同图难负样本约束，恰好不利于遥感小目标和非唯一目标。

因此第二轮完整采用“分层诊断 → 定位头升级 → 小目标/硬负损失 → 系统化训练控制 → 只读离线数据增强”五项方案。共享视觉特征升级与外部数据预训练已完成论证，但当前阶段暂缓。默认 v2 部署 checkpoint 理论 FP32 参数大小控制在 40 MiB 内；只有在完整固定验证集上获得明确收益时，才允许扩大到 64 MiB。

## 2. 当前事实基线

### 2.1 第一轮训练与真实测评

| 项目 | 第一轮完整验证 | 2026-07-10 真实测评子集 |
| --- | ---: | ---: |
| 样本数 | 16,152 | 100 |
| Acc@0.5 | 0.3411 | 0.3800 |
| Acc@0.7 | 0.1417 | 0.2000 |
| Mean IoU | 0.3415 | 0.3482 |
| Uniqueness accuracy | 0.9012 | 0.9200 |

100 样本结果比完整验证集 Acc@0.5 高约 3.9 个百分点，说明小样本结果不能用于最终选型。第二轮所有候选必须在固定完整验证集上比较。

当前权重：

- checkpoint：`modules/visual_grounding/weights/grounding_head.pth`
- 参数量：2,102,791
- 文件大小：8,418,129 bytes，约 8.03 MiB
- 真实测评暖机后中位推理约 124 ms，P95 约 128 ms；包含首次加载的平均值约 147 ms
- 真实测评 `nvidia-smi` 最大显存约 2,604 MiB

### 2.2 本地 VRSBench 分布核验

按当前 `Annotations_train/val` 和模块过滤规则统计：

| 分布 | train | val |
| --- | ---: | ---: |
| 图像数 | 20,264 | 9,350 |
| 有效指代样本 | 36,297 | 16,152 |
| 非唯一目标 | 63.2% | 58.3% |
| bbox 面积小于整图 1% | 44.3% | 40.2% |
| bbox 面积中位数 | 1.32% | 1.82% |

训练交付摘要把训练规模写成“20,228 图/样本”，与当前代码口径下 36,297 条指代样本并非同一统计单位。它不必然证明第一轮漏训，但第二轮开始前必须保存实际 manifest 的图像数、指代样本数、跳过原因和 SHA256，消除口径歧义。

样本对显示，大型、结构规则的网球场和体育场定位较好；车辆等小目标的框中心和高宽误差明显。该现象与上述小目标占比、单尺度汇聚结构一致。

## 3. 对五个问题的明确回答

### 3.1 权重是否必须限制在 8–40 MB

不必把 40 MB 当成主办方硬限制。官方评分同时考察任务性能、参数量/存储、推理速度和峰值显存，资源效率共占 40 分；因此应以实测的性能—资源增益决定模型大小。

但当前 8.03 MiB 模型还有充足的结构升级空间，没有理由一开始就突破 40 MiB。按现有结构测算：

| 视觉维度 | hidden_dim | 参数量 | FP32 参数理论大小 |
| ---: | ---: | ---: | ---: |
| 1024 | 256 | 2.10M | 8.02 MiB |
| 1536 | 256 | 2.23M | 8.52 MiB |
| 1536 | 384 | 3.94M | 15.03 MiB |
| 1536 | 512 | 6.04M | 23.04 MiB |
| 1536 | 768 | 11.42M | 43.56 MiB |

建议采用以下预算门槛：

- 首选区间：`<= 40 MiB`。先完成原始 1536 维特征、上下文化文本编码和轻量空间解码器。
- 条件放宽：`40–64 MiB`，即相对文档上界最多增加 60%。只有完整验证集相对第一轮至少提升 Acc@0.5 5 个百分点，或 Acc@0.7 4 个百分点，并且真实推理 P95、峰值显存仍合格时才接受。
- 不建议区间：`> 64 MiB`。若进入该区间，必须与队长重新核算系统总包、国产边缘芯片部署和每 MiB 带来的指标收益。

### 3.2 共享视觉特征到底来自哪里

它不是来自某个已训练任务模块的 LoRA，也不是复用 `visual_qa`、`image_captioning` 等模块训练后的特征。

实际路径是：

`SharedVisionEncoder` → 进程级 `SharedMLLMRuntime` → Qwen2-VL-2B-Instruct 基座模型 → `get_image_features()`。

`SharedVisionEncoder` 明确打开不带任务 adapter 的 base-model session，因此其他模块的 LoRA 不会影响视觉定位特征。当前全局配置使用 Qwen2-VL-2B-Instruct，并以 INT4 为首选加载精度。Qwen2-VL 的动态分辨率和视觉 token 机制本身适合不同尺寸图像，但当前项目又把视觉输出从 1536 维固定池化到 1024 维。Qwen2-VL 的技术报告可参见：[Qwen2-VL](https://arxiv.org/abs/2409.12191)。

### 3.3 共享视觉特征能否继续优化

可以，分三层推进：

1. **模块内、低风险**：取消 1536→1024 的固定通道池化，保留原始特征，由 GroundingHead 的可学习线性层完成投影；构建轻量多尺度 token 金字塔，并增加显式中心热图/区域监督。
2. **训练策略、中风险**：比较 INT4 与 FP16/BF16 视觉特征缓存的精度差异，确认量化视觉塔是否造成可测损失。部署仍优先 INT4；若差异显著，再评估“语言塔 INT4、视觉塔较高精度”的混合量化方案。该方案会涉及 `shared/**`，必须由队长/队员 A 协调，队员 D 不能擅自修改。
3. **域适配、高风险**：使用 RemoteCLIP、GeoRSCLIP 或 GeoPix 作为离线教师，蒸馏遥感域语义/空间能力到轻量头；不建议直接在部署中再加载一套大视觉模型。RemoteCLIP 和 GeoRSCLIP 的论文分别表明遥感域视觉—语言预训练可改善遥感语义表征与语义定位：[RemoteCLIP](https://arxiv.org/abs/2306.11029)、[RS5M/GeoRSCLIP](https://arxiv.org/abs/2306.11300)。

### 3.4 第二轮训练参数如何调整，能否持续试验组合

可以持续试验，但应采用固定开发集、受控搜索和最终一次完整验证，而不是反复看官方验证集后调参。

建议：

- 从官方 train 按图像 ID 分出固定 90% train / 10% dev；同一图像的多个指代不能跨集合。
- 官方 val 只用于阶段候选和最终候选复验，不能参与训练或持续超参搜索。
- 快速筛选使用一个固定 seed；最终前两名各运行 3 个 seed，报告均值和标准差。
- max epochs 设为 100–120，同时加入 5% warmup、early stopping（patience 12–15）。这比无条件训练 100 epoch 更合理。
- 第一轮学习率网格：`3e-5 / 5e-5 / 1e-4 / 2e-4`；优先比较 `5e-5`、`1e-4`。
- batch size 首选 32；显存允许可试 64。必须记录实际 token 数和显存，不能只记录样本 batch。
- `num_workers=4` 是数据吞吐参数，通常不影响精度；按训练机吞吐试 4 或 8 即可。
- FP32 训练只需约 0.83 小时，稳定且成本低，可以保留为最终候选精度基线；BF16 可用于快速筛选并与 FP32 做等价性验证。precision 不是当前主要精度杠杆。
- 当前已按 Mean IoU 保存 best checkpoint，但第二轮应同时保存 Mean IoU、Acc@0.5、Acc@0.7 三类 top-k，最终做 Pareto 选择，避免只优化平均框而牺牲高 IoU 精度。

文档“闭环要求”里的具体 epoch 和学习率可以调整；不能放弃的是可复现证据、固定数据划分、完整评测和正式产物回传。

### 3.5 是否采用数据增强，可用哪些数据集

可以，且值得做，但视觉定位的几何增强必须同步变换 bbox 和指代文本。

模块内增强建议：

- 第一优先：轻度亮度/对比度/饱和度、轻度模糊、传感器噪声、压缩扰动；不改变 bbox 和方位语义。
- 第二优先：水平/垂直翻转，同时变换 bbox，并可靠改写 `left/right`、`top/bottom`、`upper/lower`、`left-most/right-most` 等表达。
- 谨慎使用 90° 旋转：必须覆盖全部绝对和相对方向词，并有单元测试证明文本与框同步。
- 暂不使用无约束随机裁剪、Mosaic 或 CutMix：它们可能删除指代目标或关系参照物，制造错误语言监督。
- 现有特征缓存是一图一特征，像素增强不会自动生效。实现时必须为增强视图生成独立缓存键，或增加模块内可复现的增强特征缓存流程。

直接适合监督预训练/联合训练的数据集：

1. **VRSBench Referring**：最终域的主数据，52,472 条对象引用；必须保持最高采样权重。官方论文指出其大量样本包含同类多实例，且非唯一目标显著更难：[VRSBench 论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/05b7f821234f66b78f99e7803fffa78a-Paper-Datasets_and_Benchmarks_Track.pdf)。
2. **DIOR-RSVG / RSVGD**：图像—表达—bbox 三元组，适合先预训练再回到 VRSBench 微调。其研究强调多尺度视觉与多粒度文本融合对遥感背景杂乱和尺度变化的重要性：[RSVG 论文](https://arxiv.org/abs/2210.12634)。
3. **OPT-RSVG**：25,452 图、48,952 图文对，14 类，车辆样本较多，适合补充小目标和方向表达；官方实现与数据说明见 [OPT-RSVG](https://github.com/like413/OPT-RSVG)。
4. **RSVG-HR**：高分辨率和不显眼小目标，可作为小目标专项预训练/验证补充；使用前核验许可和划分。
5. **GeoPixInstruct**：65,463 图、140,412 实例，含文本、bbox 和 mask，可用于 bbox/区域辅助训练或教师伪标签；GeoPix 使用类级地理上下文记忆处理多尺度目标：[GeoPix](https://arxiv.org/abs/2501.06828)。
6. **refGeo**：约 161k 图文对，覆盖 HBB、OBB 和 mask；如数据确实可获取且许可兼容，可作为后期候选：[GeoGround](https://arxiv.org/abs/2411.11904)。

RS5M、RemoteCLIP 数据、DOTA、DIOR 检测标注缺少严格的指代表达，不能直接当视觉定位监督；它们只适合视觉预训练、教师训练或经过质量控制的文本构造。VRSBench 本身建立在 DOTA-v2 和 DIOR 图像上，引入这些来源前必须按图像内容哈希去重，避免把 VRSBench val 图像泄漏到训练集。XLRS-Bench 继续保持仅评测，不参与训练、阈值选择或超参搜索。

## 4. 指标偏低的根因排序

### P0：文本编码能力不足

当前 `encode_text_tokens()` 使用哈希桶，`GroundingHead` 对 token embedding 做均值池化。它无法可靠表示词序与组合关系，例如：

- “the vehicle to the right of the toll station”
- “the slightly smaller tennis court below and to the right of the larger court”
- “top-most / left-most / second-largest”

这些恰好是 VRSBench 非唯一目标消歧的核心。VRSBench 官方结果也显示所有方法在非唯一目标上明显下降；当前 val 中 58.3% 是非唯一目标。

### P0：空间监督过弱

当前模型只用文本向量对视觉 token 做一次点积注意力，然后汇聚为一个向量回归 bbox。注意力本身没有目标区域监督，因此模型可能依赖全局类别与位置先验。应增加：

- token 级中心热图或 bbox 内区域监督；
- 多尺度视觉 token；
- 同图不同表达的 hard-negative 对比损失；
- 对非唯一、小目标样本的分层采样。

Grounding DINO 的语言引导 query 选择与跨模态 decoder，以及遥感 RSVG 的多层跨模态特征，都支持“更紧密的多阶段融合”优于一次全局汇聚这一方向：[Grounding DINO](https://arxiv.org/abs/2303.05499)、[RSVG](https://arxiv.org/abs/2210.12634)。

### P0：固定通道池化可能破坏视觉表征

本地 Qwen2-VL 配置的视觉输出维度为 1536；当前 `adaptive_avg_pool1d` 沿特征通道压到 1024。通道不是天然的一维空间轴，固定平均没有任务学习能力。应先做消融：

- A：当前 1024 固定池化；
- B：保留 1536，由 head 的 learned linear 投影；
- C：1536 + LayerNorm + gated adapter。

该改动只把当前结构从约 8.02 MiB 增加到约 8.52 MiB，成本很低。

### P1：小目标和多实例占比高

train 中 44.3% 目标面积小于整图 1%，63.2% 为非唯一目标。第一轮样本对中网球场、体育场等大结构较好，而车辆明显较差。应报告按面积、类别、unique/non-unique、绝对/相对关系分层的 Acc@0.5、Acc@0.7 和 Mean IoU，避免总分掩盖失败模式。

### P1：冻结 INT4 通用视觉塔缺少遥感域适配

第一轮用 INT4 Qwen2-VL 缓存视觉特征并冻结视觉塔，训练只更新轻量 head。这样资源效率很好，但遥感小目标、俯视纹理和空间关系可能没有充分适配。先做 INT4/FP16 特征质量消融；若差异不大，保留 INT4。若差异显著，再申请共享层面的混合量化或 task-specific visual adapter，不应直接在 D 模块中加载第二套大模型。

### P1：训练选择和诊断口径不完整

- 只按 Mean IoU 保存 best，不保证 Acc@0.7 最优。
- 没有 warmup、early stopping、top-k checkpoint 和多 seed 报告。
- 交付包没有训练历史，无法判断第 50 epoch 是否仍在提升或已经过拟合。
- “调整 IoU 阈值”不能提高标准 Acc@0.5/0.7；这两个评测阈值必须固定。当前模块每次只返回一个框，调置信度阈值也不能解决定位质量。

## 5. 推荐结构：VG-Head v2

目标是在不新增第二套部署视觉基座的前提下，把 head 控制在 40 MiB 内。

1. 保留 Qwen2-VL 原始 1536 维空间 token。
2. 用 learned projection 映射到 hidden 384 或 512。
3. 文本侧增加位置编码和 2 层轻量 Transformer/GRU，保留 token 级表示；词表优先采用经 VRSBench 训练语料构建的 4k–8k 子词表，避免哈希碰撞。若要复用 Qwen 文本隐藏状态，必须先协调新增共享接口。
4. 将二维 token grid 构造成 1×、2×、4×轻量多尺度特征。
5. 用 token 级文本—视觉 cross-attention 生成目标中心热图；由热图区域特征回归中心偏移和宽高。
6. 对同一图像的不同指代表达增加 hard-negative ranking/contrastive loss。
7. bbox 训练阶段避免先 clamp 再计算全部损失；在稳定的 `cxcywh` 空间做 L1，在 `xyxy` 空间做 GIoU，最终后处理时再裁剪。
8. 保留 IoU confidence 与 uniqueness 输出，但把 uniqueness 定位分层指标和 uniqueness 二分类准确率分开报告。

## 6. 分阶段实验矩阵

| 阶段 | 实验 | 关键变量 | 晋级条件 |
| --- | --- | --- | --- |
| D0 | 数据/评测诊断 | manifest 数量、分层指标、固定 split | 统计口径可复现 |
| B0 | 精确复现第一轮 | 当前结构与参数 | 指标误差在合理浮动内 |
| B1 | 纯超参搜索 | LR、batch、warmup、early stop、seed | 完整 dev 明确优于 B0 |
| A1 | 原始视觉维度 | 1536 learned projection，hidden 256/384/512 | 每 MiB 有正收益 |
| A2 | 文本上下文化 | 轻量子词编码 + 2 层上下文模型 | 非唯一目标明显提升 |
| A3 | 空间监督 | 多尺度 token + 热图/区域损失 | 小目标 Acc@0.5/0.7 提升 |
| A4 | 内部增强 | 光度扰动、语言同步翻转、分层采样 | 全局指标不退化 |
| E1 | 外部 RSVG 预训练 | DIOR-RSVG、OPT-RSVG，去重后再微调 | VRSBench 完整 val 提升 |
| T1 | 教师/域适配 | GeoPix、RemoteCLIP/GeoRSCLIP 离线蒸馏 | 收益覆盖复杂度与成本 |

推荐先筛选：

- LR：`5e-5 / 1e-4 / 2e-4`
- batch：`16 / 32`
- max epochs：`100 / 120`
- warmup：`5%`
- early stopping patience：`12–15`
- hidden：`384 / 512`
- seeds：筛选 `42`；决赛候选 `42 / 3407 / 20260710`

不要一次同时改变全部因素。每一阶段保留当前最佳作为 control，仅让获得稳定收益的组件进入下一阶段。

## 7. 第二轮交付验收线

### 7.1 质量

- 完整 VRSBench val：Acc@0.5 `>= 0.45`
- Acc@0.7 `>= 0.25`
- Mean IoU `>= 0.45`
- 同时报告 unique/non-unique、bbox 面积四档、主要类别与关系表达分层指标
- 3 seeds 报告均值、标准差和最佳 checkpoint，不只报单次最好值

### 7.2 资源

- 首选 checkpoint `<= 40 MiB`
- 条件放宽上限 `64 MiB`
- RTX 5060 8GB 真实路径暖机后 P95 建议 `<= 250 ms`
- 首次加载耗时与暖机后耗时分开报告
- 真实链路 `nvidia-smi` 峰值建议不高于当前约 2.6 GiB 太多；若超过 3 GiB，必须说明指标收益

### 7.3 工程与证据

- 单元测试、Schema、dry-run、mock smoke、真实小样本和完整评测全部通过
- 生产模式缺权重明确失败，不回退 mock
- 训练输出包含：冻结配置、代码提交、数据清单统计/SHA256、训练历史、top-k checkpoints、完整与分层指标、资源采样、8 个以上样本对
- 外部数据记录来源、许可、划分、去重和类别映射
- 教师权重、伪标签、缓存、中间 checkpoint 和 outputs 不进入普通 Git
- 训练中出现 shape、Schema、参数或数据逻辑错误时立即停止并记录，不把临时改码后的连续训练产物作为正式结果

## 8. 不建议的做法

- 只把 epochs 从 50 改到 100，然后期待解决文本与空间建模缺陷。
- 单纯扩大 hidden_dim，却继续使用哈希词均值和固定视觉通道池化。
- 通过修改 Acc@0.5/0.7 的评测阈值“提高指标”。
- 在未同步改写方位文本时做翻转或旋转。
- 对含关系参照物的样本做无约束裁剪、Mosaic 或 CutMix。
- 在官方 val、XLRS-Bench 或隐藏测试上反复调参。
- 未验证教师在固定人工标注集上的质量，就大量混入 GeoPix 伪标签。
- 为了域适配直接在部署中叠加第二套大型视觉编码器，却不测总包、显存和速度。

## 9. 执行顺序建议

1. 先实现 D0：数据清单与分层评测，不改模型结论。
2. 精确复现 B0，并确认训练曲线、完整指代样本数和 best epoch。
3. 完成 A1（1536 learned projection）和小规模 B1；这是成本最低、最值得优先验证的改动。
4. 完成 A2/A3：上下文化文本 + 显式空间监督，作为第二轮主模型。
5. 加入安全增强和难例/小目标分层采样。
6. 暂缓项：若前五项完整实施后仍未达标，再申请引入 DIOR-RSVG/OPT-RSVG 预训练。
7. 暂缓项：共享视觉特征升级及 GeoPix/RemoteCLIP/GeoRSCLIP 蒸馏放在后续路线；涉及 `shared/**` 时须由队长/队员 A 授权。

该顺序优先解决已确认的结构性瓶颈，同时把每次精度提升与新增参数、速度、显存成本对应起来，符合比赛“性能—尺寸—资源平衡”的评分逻辑。

## 10. 2026-07-11 实施记录

### 10.1 已完整落地的前五项

1. **分层评测与失败诊断**：评测输出增加 tiny/small/medium/large、unique/non-unique、绝对空间/相对关系/属性描述和类别分层；可输出最低 IoU 失败样本。训练集按 image ID 固定拆分 fit/dev，同图多条指代不会跨集合，官方 val 不参与逐 epoch 调参。
2. **VG-Head v2**：增加训练语料固定词表、文本位置编码、2 层 Transformer、2 层双向跨模态注意力、二维视觉位置编码、显式 token 热图和两阶段 bbox refinement。旧 v1 checkpoint 按 state-dict 结构自动识别并保持可加载。
3. **小目标与硬负损失**：加入面积自适应样本权重、中心距离、token 区域监督、框外 hardest-negative ranking 和中间阶段 bbox 辅助损失；保留 bbox、GIoU、IoU confidence 与 uniqueness 损失。
4. **系统化训练控制**：默认 100 epochs、batch 32、BF16、5% warmup、cosine decay、patience 15 early stopping、3 个 top-k；模型训练 `seed` 可变，但 `split_seed=42` 与 `augmentation_seed=42` 固定，确保 3-seed 使用相同 fit/dev 和增强样本；同时保存 composite、Mean IoU、Acc@0.5 和 Acc@0.7 最优 checkpoint。综合选模分数为 `0.40*MeanIoU + 0.35*Acc@0.5 + 0.25*Acc@0.7`。
5. **原始数据只读增强**：默认对固定 50% fit 图像离线生成 photometric 与 1.25 倍多尺度视图，生成图片、manifest 和 feature cache 全部位于 Git 忽略的 output_dir。实现了 bbox/方向文本同步的水平、垂直和 180° 变换，但默认不开启；90°/270° 因方向语料尚未完成审计而明确拒绝。

默认 v2 为 hidden 320、4,096 词表、10,387,852 参数，理论 FP32 参数大小约 39.63 MiB，满足单模块 ≤20M 参数和首选 ≤40 MiB 权重预算。hidden 384、8,192 词表方案约 61.5 MiB，仅保留为完整验证指标显著提升时的条件放宽候选。

### 10.2 已论证但暂缓的路线

- **共享视觉特征升级**：保留原始 1536 维视觉特征、可学习投影、视觉塔混合精度或遥感域 adapter。当前不实施，原因是会涉及 `shared/**` 或全局配置，超出队员 D 修改权限。
- **外部数据/教师路线**：DIOR-RSVG、OPT-RSVG、RSVG-HR、GeoPix、RemoteCLIP/GeoRSCLIP。当前不实施；后续启用前必须完成许可证、内容哈希去重、VRSBench val 泄漏检查和教师人工质量验证。

### 10.3 验证与后续训练

- 模块测试：30 passed；全量测试：212 passed；`scripts/accept_module.py --module visual_grounding` 全部 PASS；`compileall` 与 train/evaluate dry-run 通过。当前环境未安装 `ruff`，因此没有把静态检查器写成已通过。
- 第一轮默认真实 checkpoint 可由新加载器兼容读取：8,418,129 bytes、v1、2,102,791 参数、epoch 49；该项只证明权重格式兼容，不等同于真实端到端推理。
- 真实准备确认 VRSBench train 20,264 images / 36,297 samples，val 9,350 images / 16,152 samples；8 个 fit 小样本生成 8 个隔离增强样本，源数据未改写。
- 已使用本地完整 `models/Qwen2-VL-2B-Instruct` 真实加载 `Qwen2VLProcessor`，共享 MLLM 以 int4 在 CUDA 成功加载；缓存训练图像 9 张、dev 图像 3 张。
- 真实 smoke：16 个训练样本、4 个 dev 样本、BF16、batch 2、1 epoch 完整通过；训练 loss=4.6765，dev Mean IoU=0.0742、Acc@0.5=0、Acc@0.7=0。该 4 样本 dev 指标仅证明链路，不用于模型选型或正式效果结论。
- 可复现性补充：模型训练 `seed=3407`、固定 `split_seed=42` 与 `augmentation_seed=42` 的同规模真实 smoke 也已通过；训练 loss=4.6986，dev Mean IoU=0.0924、Acc@0.5=0、Acc@0.7=0。该结果同样仅验证链路。
- 已产生仅供 smoke 验证的四类 checkpoint；它们位于 Git 忽略 output_dir，不会提交。下一步是固定实验矩阵、3 seeds 训练和完整 VRSBench val 评测；不得用 mock smoke 替代真实验收。
