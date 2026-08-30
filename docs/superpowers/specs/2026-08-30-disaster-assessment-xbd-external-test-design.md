# 灾害评估 xBD 外部测试设计

## 1. 目标

在不重新训练、不重新选模、不调整阈值的前提下，使用已经下载到
`E:\xbd\xView2` 的 xBD 数据补充洪灾和地震外部泛化评测。评测对象固定为当前 Round 2
选出的灾害证据头与最终灾害 LoRA，结果不得覆盖 EBD official-test 或训练产物。

本轮只评测三个事件：

- `mexico-earthquake`，映射为 `earthquake`；
- `midwest-flooding`，映射为 `flood`；
- `nepal-flooding`，映射为 `flood`。

## 2. 非目标

- 不把任何 xBD 样本加入 train/dev、容量搜索、学习率搜索或三 seed 训练；
- 不使用 xBD 指标重新选择 checkpoint、LoRA 或置信度阈值；
- 不修改或重新冻结现有 `disaster-assessment-round2` 执行包；
- 不接入 `tier3` 或其他灾种；
- 不恢复许可审批文件、人工签署或 H1/H2/H3 选择门禁；
- 不把 RSCC-QvQ 生成描述声明为 xBD 官方人工描述真值。

## 3. 数据范围与隔离

只读取下载包中的 `test_images_labels_targets.tar.gz` 和
`hold_images_labels_targets.tar.gz`。`train_images_labels_targets.tar.gz` 保留给未来训练实验，
`tier3.tar.gz` 不读取。准备结果写到调用方指定的仓库外目录，清单只保存相对路径，因而可以整体
转移到 4090 主机后重新定位。

准备程序必须生成数据审计，至少记录：归档 SHA256、上游 split、事件、原始图像对 ID、原始尺寸、
成功配对数、缺失文件、重复 ID、未知损伤标签、四裁块数量以及输出文件 SHA256。审计由程序自动
生成，不要求人工签名。

## 4. RSCC 兼容预处理

xBD 原始图像为 1024×1024，当前灾害模型按 512×512 的 EBD/RSCC 分布训练。每个原始 pre/post
图像对严格按 RSCC 作者的固定规则切成四个象限：

| part | 像素框 `(left, top, right, bottom)` |
| --- | --- |
| `part1` | `(0, 0, 512, 512)` |
| `part2` | `(512, 0, 1024, 512)` |
| `part3` | `(0, 512, 512, 1024)` |
| `part4` | `(512, 512, 1024, 1024)` |

程序不得对非 1024×1024 影像进行隐式缩放；尺寸不符必须写入审计并失败。pre/post 必须具有相同
原始 ID、事件、尺寸和合法的时间角色。

## 5. 建筑损伤真值

以 post-disaster JSON 的 `features.xy` 像素坐标多边形为真值源，生成 8-bit 类别索引 mask：

| xBD subtype | class id |
| --- | --- |
| 背景 | `0` |
| `no-damage` | `1` |
| `minor-damage` | `2` |
| `major-damage` | `3` |
| `destroyed` | `4` |
| `un-classified` 或缺失 subtype | `255`，评测忽略 |

多边形覆盖冲突采用固定优先级 `destroyed > major > minor > no-damage`，保证结果与遍历顺序无关。
解析器必须支持 xBD 实际使用的 `POLYGON` 和 `MULTIPOLYGON`，并拒绝越界、非有限坐标或无法解析的
几何。四个 512 mask 与影像使用完全相同的裁切框。

## 6. 外部测试清单

每个 512 样本包含：

- 稳定的 `sample_id`；
- 上游 `test/hold` split；
- `event_id`、`original_pair_id`、`part_id`；
- `image_t1`、`image_t2`、`damage_mask` 相对路径；
- 唯一灾种真值；
- `source_dataset=xBD`、固定 taxonomy/label-map ID；
- 原始 JSON、图像和派生文件 SHA256；
- `evaluation_only=true`。

训练数据加载器必须拒绝 `evaluation_only=true` 的记录，防止未来误接入训练。

## 7. 推理设计

新增独立 `xbd-external-test` 执行入口，不复用 EBD `official-test` 的测试清单，也不修改 Round 2
runner。执行入口接受数据归档根目录、准备目录、Round 2 输出目录、Qwen 基座路径和外测输出目录。

推理前校验：

- checkpoint 与 LoRA 文件存在且 SHA256 与 deployment 记录一致；
- taxonomy、label map 和模型结构与当前模块一致；
- 外测清单只含三个允许事件和 `evaluation_only=true`；
- 输出目录位于仓库外；
- 推理模型处于 eval/no-grad 状态，不创建优化器或 scheduler。

证据头在全部 512 样本上运行。报告生成采用固定 SHA256 排序抽样：英文每事件 100 个 crop，中文
每事件 30 个 crop。抽样清单在推理前生成并冻结；中文样本是英文样本的确定性子集。这样保留双语
合同评测，同时避免在 5,000 级样本上重复执行昂贵的生成。

## 8. 指标

### 8.1 灾种分类

- 全 taxonomy Macro-F1、每类 F1、AUROC 和 ECE；
- 本轮目标类 `earthquake`、`flood` 的 precision/recall/F1；
- tile 级指标；
- 同一原图四个 tile 概率取算术平均后的原图级指标；
- `mexico-earthquake`、`midwest-flooding`、`nepal-flooding` 逐事件指标。

### 8.2 建筑损伤

- 忽略真值为 255 的像素；
- 五类 Macro-F1、mIoU、每类 F1/IoU；
- 512 tile 级指标；
- 四象限重新拼接后的 1024 原图级指标；
- 逐事件指标与有效监督像素数。

### 8.3 报告质量

- `language=en/zh` 的实际语言合同通过率；
- 与证据头输出的事实一致率；
- 禁止结论率；
- 非空率、唯一报告率、Distinct-1/Distinct-2；
- 重复句率和跨样本模板复制率；
- 每个事件分别统计，避免大事件掩盖小事件问题。

原始 xBD 不提供灾害描述文本，因此 BLEU、METEOR、ROUGE-L 和 CIDEr 不作为主指标。本地
`RSCC_qvq.jsonl` 中能对齐到这些样本的描述可以生成单独的 `rscc_caption_auxiliary.json`，只作
辅助分析，并在报告中明确标注为 RSCC 生成参考而非 xBD 官方真值。

## 9. 输出与判定

所有结果写入仓库外的独立目录：

```text
xbd-external-test/
  audit.json
  manifest.jsonl
  report-sample-manifest.jsonl
  predictions-head.json
  predictions-report-en.json
  predictions-report-zh.json
  stitched-damage-masks/
  evaluation.json
  resource-report.json
```

数据完整性、模型身份、事实安全和运行时异常属于硬失败。性能指标与现有 Round 2 阈值并列展示，
但本次外测不得据此自动调参或启动训练；未达阈值只记录为外部泛化不足。

## 10. 测试与文档

使用 pytest 临时目录构造最小 xBD tar.gz：包含一个 1024 pre/post 对、四种已分类损伤多边形和一个
未分类多边形。自动测试覆盖归档选择、事件过滤、配对、四裁块、WKT 解析、类别优先级、255 忽略、
整图拼接、事件聚合、确定性报告抽样、双语指标、仓库外输出以及训练加载器拒绝外测记录。

模块文档和训练执行说明需要明确：xBD 是冻结模型外部评测，不改变 EBD-only 训练声明，也不补回
`affected_area` 能力。
