# RSCC 洪涝条件化变化描述训练方案

## 目标

在不推翻现有 `change_captioning` 模块的前提下，训练一个新的混合 LoRA：保留通用变化描述能力，并在用户明确选择“洪涝灾情分析”时输出可见洪涝变化及受影响目标。洪涝不是由模型在该模式中自主分类得到的，而是前端提供的已知场景条件。

## 两类训练任务

| 任务模式 | 数据来源 | 条件提示词 | 监督目标 |
|---|---|---|---|
| 普通变化描述 | 既有 LEVIR-MCI 英文样本 | 现有英文通用变化描述提示词 | 客观、简洁描述双时相可见变化。 |
| 洪涝灾情分析 | 清洗后的 RSCC Pakistan Flooding 样本 | 本文的固定英文洪涝提示词 | 描述可见水体扩张、淹没和受影响地物，不推断灾害等级、数量、伤亡或成因。 |

洪涝提示词必须在训练和推理阶段逐字一致：

```text
<image>
<image>
Known context: this area experienced flooding. Compare the two remote-sensing images and describe only visible flood-related changes and impacts in one or two sentences. Do not infer disaster levels, exact counts, casualties, or causes.
```

## RSCC 数据与划分

RSCC 可携带数据位于 `C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC`。图像统一存储在 `images/`；每条 JSONL 的 `image_t1` 和 `image_t2` 确定灾前/灾后角色，因此无需复制到两个物理目录。

将从 3,539 个图像对中按固定种子 `20260825` 生成互斥的 80%/10%/10% 划分：训练 2,831 条、验证 354 条、测试 354 条。三份 JSONL 共用 `images/`，不重复图像文件。

目前所有样本均来自 Pakistan Flooding。该测试集只能衡量同一灾害事件内的拟合与泄漏控制，不能证明跨事件泛化。取得 Nepal 或 Midwest 图像资产后，至少应保留一个完整事件作为最终洪涝泛化测试集。

## 混合训练策略

不能把 RSCC 全量直接附加到 LEVIR-MCI 后按自然数量训练。训练前应从两个来源分别构建预备 JSONL，再以受控比例生成混合训练 JSONL。首轮建议比较：

1. 仅 LEVIR-MCI 基线；
2. 通用与洪涝样本近似 1:1 的混合；
3. 洪涝样本适度过采样的混合。

每次试验都要保留通用 LEVIR-MCI 验证集和 RSCC 洪涝验证集。训练阶段使用英文提示词和英文标签；生产中文输出继续使用现有本地化流程。

## 训练前就绪性核查

已核查的当前实现：

- `modules/change_captioning/scripts/train.py` 支持 `--train-jsonl` 与 `--eval-jsonl`，且训练 collator 使用每条记录的 `messages`、`images` 和 `caption`；RSCC 的预备 JSONL 格式可以直接读取。
- 训练入口一次只能接受一个训练 JSONL 和一个验证 JSONL；它不会自动以指定比例混合 LEVIR-MCI 与 RSCC。因此需要在训练前增加独立的、可审计的混合集准备步骤。
- 现有 `change_captioning` 输入 schema 只有图像、语言和详细度，前端也没有“普通变化描述/洪涝灾情分析”下拉框；当前推理始终使用通用提示词。必须先增加结构化 `scenario` 字段、提示词选择和前端下拉框，洪涝条件化 LoRA 才能在推理阶段得到与训练一致的条件。
- 当前 `changed_pair_weight` 只识别 `changeflag == 1`。RSCC 行没有该字段；首轮混合训练应使用 `--changed-pair-weight 1.0`，通过混合集准备阶段控制洪涝比例，不能依赖该参数对 RSCC 过采样。

## 开始训练前仍需完成的事项

1. 实现并测试 `scenario = general_change | flooding` 的模块输入、提示词构造和前端下拉框；
2. 从现有 LEVIR-MCI 注释生成固定的英文 fit/dev JSONL，并与 RSCC train/val 按实验比例合并，记录来源比例和随机种子；
3. 为洪涝模式建立生成质量验收：人工抽样检查淹没/地物描述是否与影像一致，并禁止灾害等级、精确数量和因果臆测；
4. 在独立的洪涝测试 JSONL 和原 LEVIR-MCI 测试集上分别测评；
5. 将新 LoRA 输出到新的目录，完成验收和人工审批后才替换部署 adapter。

本文件记录训练准备方案，不表示已经开始训练或修改部署模型。

## 本次准备结果（2026-08-25）

- 已生成并验证 RSCC 划分：`flooding_train.jsonl` 2,831 条、`flooding_val.jsonl` 354 条、`flooding_test.jsonl` 354 条；验证结果为 `valid: true`，无 ID 重叠、无缺失图像、时相顺序和洪涝提示词均正确。
- 已用现有训练入口对 `flooding_train.jsonl` 运行 `--prepare-only --language en`；入口成功识别 2,831 条预备样本，证明现有 collator 可读取该 JSONL 格式。
- 既有 LEVIR-MCI 注释文件存在，但预备的 `fit.jsonl` / `dev.jsonl` 尚未生成；混合训练前必须先以固定种子生成它们。
- 当前模块中未发现 `scenario` 输入字段，也未发现洪涝条件提示词。因此现在不能直接训练并部署洪涝条件化 LoRA；否则推理阶段仍只会使用通用提示词，造成训练/推理条件不一致。

RSCC 划分文件、可复现清单和验证报告位于：`C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC\annotations`。

## 混合数据准备结果（2026-08-25）

已在 `C:\Users\密码1234\Desktop\挑战杯\数据集\change_captioning_mixed` 生成首轮 1:1 图像对平衡混合集：

| 文件 | 通用变化描述 | 洪涝灾情分析 | 总记录数 | 用途 |
|---|---:|---:|---:|---|
| `mixed_train_1to1.jsonl` | 2,831 | 2,831 | 5,662 | 新 LoRA 训练。 |
| `mixed_dev_1to1.jsonl` | 354 | 354 | 708 | 训练期 `eval_loss`、早停与模型选择。 |

混合器从 LEVIR-MCI 的 6,133 个 fit 图像对和 682 个 dev 图像对中，按固定种子 `20260825` 确定性选取与 RSCC 数量相同的图像对；每个选中的 LEVIR 图像对只选一条英文参考 caption。这样两种模式按图像对和训练记录均为 1:1，避免 LEVIR 每对五条参考文本使洪涝样本被自然数量淹没，也避免重复同一洪涝图像来凑比例。全量 LEVIR 预备 JSONL 仍保留于同一目录，便于后续试验其他比例。

`mixed_validation_1to1.json` 已验证：训练集和验证集均严格 1:1，所有图像路径可用，RSCC 样本使用统一洪涝提示词，通用样本不使用该提示词，且各来源图像对没有重复。

首轮训练必须显式固定：

```text
--train-jsonl C:\Users\密码1234\Desktop\挑战杯\数据集\change_captioning_mixed\mixed_train_1to1.jsonl
--eval-jsonl C:\Users\密码1234\Desktop\挑战杯\数据集\change_captioning_mixed\mixed_dev_1to1.jsonl
--language en
--changed-pair-weight 1.0
```

其中 `changed-pair-weight` 只能保持 `1.0`：RSCC 没有 LEVIR 的 `changeflag` 字段，训练器的该参数也不能表达“洪涝比例”。混合器已经承担两类场景的比例控制。已用现有训练入口对 `mixed_train_1to1.jsonl` 执行 `--prepare-only --language en --changed-pair-weight 1.0`，成功读取 5,662 条记录。

## Round 3 独立执行包与新输出目录

已创建新执行包 `docs/training-execution/change_captioning-flooding-round3/`。它独立于历史冻结的 Round 2，包含：训练合同、训练机路径重映射工具、数据预检工具、以及 `preflight` / `train` 两阶段启动器。

新 LoRA 的唯一输出根目录为 `modules/change_captioning/outputs/flooding-mixed-round3/<RUN_ID>/adapter`。本机已对新包完成一次只读数据预检，结果保存在 `modules/change_captioning/outputs/flooding-mixed-round3/local-preflight-20260825/preflight.json`；该目录不含 adapter 权重。执行包拒绝将输出写入当前部署路径 `modules/change_captioning/weights/lora_adapter`。

在 Linux 训练机，应使用下文的可迁移数据包；其 JSONL 不含 Windows 路径。预检通过且负责人确认后，才可单独运行 `run_round3.sh train`。

## 可迁移数据包（4090 训练机）

原先的混合 JSONL 保留为本机来源文件，但 4090 训练使用以下可迁移数据包：

```text
C:\Users\密码1234\Desktop\挑战杯\数据集\change_captioning_mixed\portable\
├─ annotations/
│  ├─ mixed_train_1to1.jsonl
│  ├─ mixed_dev_1to1.jsonl
│  └─ flooding_test.jsonl
└─ images/
   ├─ levir/
   └─ rscc/
```

其中三份 JSONL 不含 Windows 或 Linux 绝对路径，图片字段均使用 `images/levir/...` 或 `images/rscc/...`。数据包包含 13,448 张实际引用图像，约 3.048 GiB；本机预检已验证全部 13,448 个图片引用均为相对路径且可访问。

将整个 `portable/` 目录复制到 4090 后，以该目录为 `--image-root` 即可，不需要重写 JSONL。例如：

```bash
export IMAGE_ROOT=/srv/data/change_captioning_mixed/portable
export MIXED_TRAIN_JSONL=$IMAGE_ROOT/annotations/mixed_train_1to1.jsonl
export MIXED_DEV_JSONL=$IMAGE_ROOT/annotations/mixed_dev_1to1.jsonl
```

训练器新增 `--image-root`：绝对路径样本继续兼容；相对路径必须显式提供该根目录，且任何试图越出根目录的路径会被拒绝。Round 3 执行包的 `preflight` 和 `train` 两阶段都已传入这一参数。
