# 星瀚智算全部模块本地 4090 训练方案

> **归档说明（2026-07-31）**：本文是训练阶段使用的历史方案，保留用于复现训练思路和
> 交付要求。五个第二轮模块已经完成候选选择、本机部署评测和默认路径替换；当前结论以
> `docs/second-round-evaluation/README.md`、`summary.md` 和各模块审批记录为准。

面向对象：队员B、队员C、队员D  
编写日期：2026-06-27  
最近更新：2026-07-09
适用机器：本地 Linux RTX 4090 训练电脑  
项目根目录：以 4090 电脑实际 clone 路径为准，下文统一写作 `<STARVISION_ROOT>`

## 0. 本轮训练范围

本轮进入本地 RTX 4090 实训的模块共 6 个：

1. `change_detection`：变化检测，队员B，LEVIR-MCI，训练轻量 `TinyCDLite` 检测器。
2. `change_captioning`：变化描述，队员B，LEVIR-MCI，训练 Qwen2-VL LoRA adapter。
3. `image_captioning`：图像描述，队员C，VRSBench Caption，训练 Qwen2-VL LoRA adapter。
4. `visual_qa`：视觉问答，队员C，VRSBench + MME-RealWorld RS，训练 Qwen2-VL LoRA adapter。
5. `visual_grounding`：视觉定位，队员D，VRSBench Referring，训练轻量 `GroundingHead`。
6. `object_counting`：目标计数，队员D，VRSBench + 教师伪标签/蒸馏，训练轻量 `TinyObjectDetector`。

当前阶段结论（队长口径）：

当前 6 个模块均已回传第一轮训练结果产物，统一视为“第一轮训练结束”。这只是训练阶段闭环标志，不代表最终效果达标、默认生产路径已全部落位或比赛提交可用。所有队员拉取 `main` 后，需要阅读自己模块的 `docs/training-results/<module>.md`，并把第二轮质量改进作为后续工作项；具体改进方向可由队长和模块负责人后续再定。

| 模块 | 第一轮结束标志 | 第二轮提醒 |
| --- | --- | --- |
| `image_captioning` | LoRA adapter 已放入默认本机路径，并已有真实权重验收报告。 | 继续整理展示样例、复查指标口径并优化真实推理耗时。 |
| `visual_qa` | LoRA adapter 已放入默认本机路径，已有交付包路径真实验收。 | 补默认路径复验；direction、size、position、object_category 等弱项需第二轮改进。 |
| `visual_grounding` | `grounding_head.pth` 已放入默认本机路径，训练链路已跑通。 | Acc@0.5、Acc@0.7、Mean IoU 均未达目标，必须进入第二轮改进；方向待定。 |
| `change_captioning` | LoRA adapter 已放入默认本机路径。 | 补 `--real` 真实 adapter 验收报告，并确认双图变化描述质量。 |
| `change_detection` | 监督基线和 Change-Agent 蒸馏产物均已交付。 | 当前优先候选是 `change_detector_ca_best_distill.pth`；默认配置需显式指向或重命名，并继续冲刺 MIoU 目标。 |
| `object_counting` | 监督基线和 yolov8x-obb 蒸馏对比产物均已交付。 | 第一轮监督基线优于蒸馏，默认项目权重尚未落位；计数指标偏低，需第二轮改进。 |

硬性要求：蒸馏模块必须保留教师使用记录和 baseline 对比。若蒸馏结果未超过监督基线，
不得为了形式上的“蒸馏亮点”覆盖更优的监督权重；必须在文档中说明失败原因和下一轮计划。

## 1. 红线要求：训练报错不要改代码

本轮训练任务的目标是跑通既有训练流程并产出权重，不是让队员边训练边改实现。训练过程中一旦出现代码报错，必须按下面流程处理：

1. 立即停止当前训练命令，不要自行修改 `.py`、`.yaml`、Schema、模块接口或训练逻辑。
2. 在微信群反馈报错，至少包含：模块名、执行命令、当前 Git commit、完整错误栈、数据路径结构截图或 `tree -L 3` 输出、`nvidia-smi` 输出。
3. 如果只是路径、环境变量、缺少数据、缺少模型权重、pip 依赖未安装这类运行环境问题，可以在群里说明后调整本机路径或安装依赖。
4. 如果涉及代码逻辑异常、参数不匹配、tensor shape 不一致、训练脚本 bug、Schema 不一致，必须等队长或模块负责人确认后再改代码。
5. 所有代码修复必须走正常 Git 分支、Review 和测试流程，不允许直接在训练机临时改代码后继续训练并把权重当正式结果。

微信群报错模板：

```text
模块：
负责人：
Git commit：
执行命令：
数据路径：
模型/adapter 路径：
环境：python --version / torch.__version__ / nvidia-smi
完整报错：
我已停止训练，未修改代码。
```

## 2. Linux 本地 4090 通用准备

### 2.1 进入项目根目录

队员先进入自己 4090 电脑上的 StarVision clone 目录：

```bash
cd <STARVISION_ROOT>
```

不要假设路径是 Windows 的 `C:\Users\Administrator\Desktop\StarVision`，也不要在命令中写死任何队长电脑的绝对路径。

### 2.2 推荐统一环境

推荐使用：

- Linux x86-64
- NVIDIA RTX 4090 24GB
- NVIDIA Driver 能支持 CUDA 12.8 wheel
- Python 3.11
- PyTorch 2.8.0 + torchvision 0.23.0 + torchaudio 2.8.0，CUDA 12.8 wheel
- transformers、peft、accelerate、bitsandbytes、pillow、jsonschema、pyyaml

说明：

- `Python 3.12 + PyTorch 2.8.0 + CUDA 12.8` 可以作为备选，但不作为首选。原因是训练依赖不只有 PyTorch，还包括 bitsandbytes、transformers、peft、数据处理库和可能的教师模型工具；Python 3.11 在深度学习训练栈里通常更稳妥。
- 官方 PyTorch 已提供 `torch==2.8.0` 的 `cu128` wheel；bitsandbytes 官方文档要求 Python >= 3.10、PyTorch >= 2.4，并提供 Linux x86-64 CUDA 12.8-12.9 预编译支持。因此本方案推荐 `Python 3.11 + torch 2.8.0/cu128`。
- 若训练机已有稳定环境，不要随意升级。先在群里贴 `pip freeze` 和验证结果，经确认后再使用。

建议建环境：

```bash
conda create -n starvision-train python=3.11 -y
conda activate starvision-train

python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install peft accelerate bitsandbytes datasets tensorboard
python -m pip check
```

如果项目 `requirements.txt` 与上面的 PyTorch 版本冲突，先不要自行降级或升级，按第 1 节规则在微信群反馈。

### 2.3 环境验证

```bash
python - <<'PY'
import torch
import transformers
import bitsandbytes as bnb

print("python ok")
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda version:", torch.version.cuda)
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("transformers:", transformers.__version__)
print("bitsandbytes:", bnb.__version__)
PY
```

监控显存：

```bash
nvidia-smi -l 1
```

### 2.4 路径约定

所有命令都从 `<STARVISION_ROOT>` 执行，文档中只使用相对路径：

```text
datasets/LEVIR-MCI/
datasets/VRSBench/
datasets/MME-RealWorld/
models/Qwen2-VL-2B-Instruct/
outputs/<module>/
modules/<module>/weights/
```

如果数据集或基座模型放在其他磁盘，不要改代码；用符号链接或命令行参数指向实际位置。例如：

```bash
ln -s /data/LEVIR-MCI datasets/LEVIR-MCI
ln -s /data/VRSBench datasets/VRSBench
ln -s /data/models/Qwen2-VL-2B-Instruct models/Qwen2-VL-2B-Instruct
```

### 2.5 命令入口规则

推荐使用模块包方式或统一入口启动训练，不要直接运行某些脚本文件路径。统一格式：

```bash
python -m modules.<module>.scripts.train --dry-run
```

或：

```bash
python scripts/train_module.py --module <module> --dry-run
```

正式训练前，每个模块必须先跑：

1. `--dry-run`
2. 小样本 1 epoch 或 10 steps
3. 全量训练

### 2.6 训练产物交付规则

每个队员训练完成后交付给队长：

- 最终部署权重或 adapter。
- `training_summary.json`：记录数据版本、Git commit、训练命令、关键超参、训练时间、峰值显存、最优指标。
- `metrics.json`：固定验证集评测结果。
- 3-5 个推理样例输入和输出。

禁止交付或提交到 Git：

- 原始数据集图片和标注。
- 教师模型权重。
- 教师 logits、教师伪标签中间大文件。
- `checkpoint-*`、训练日志目录、TensorBoard 全量日志。
- `.pth`、`.safetensors` 权重文件，除非队长最终统一要求用 Git LFS 发布。

最终产物建议路径：

```text
modules/change_detection/weights/change_detector_ca_best_distill.pth
modules/change_captioning/weights/lora_adapter/
modules/image_captioning/weights/lora_adapter/
modules/visual_qa/weights/lora_adapter/
modules/visual_grounding/weights/grounding_head.pth
modules/object_counting/weights/object_detector.pth  # 当前尚未落位，建议由监督基线 best 复制/重命名
```

## 3. 队员B：变化检测 `change_detection`

### 3.1 目标

训练轻量 `TinyCDLite`，输入双时相图像，输出变化掩码。监督训练作为 baseline，
Change-Agent/MCI 教师蒸馏作为当前更优候选。目标 MIoU 大于 80%，参数量控制在 10M 内。

数据集：`datasets/LEVIR-MCI`  
默认输出：`modules/change_detection/weights/change_detector.pth`  
当前交付推荐权重：`modules/change_detection/weights/change_detector_ca_best_distill.pth`
推荐训练：先复现实验 baseline，再执行 MCI/Change-Agent 教师蒸馏；输入 256x256，fp16。

当前反馈：

- 监督基线 best macro MIoU 约 0.577。
- Change-Agent 蒸馏 best macro MIoU 约 0.707，变化类 IoU 约 0.494。
- 当前优先验收候选是 `change_detector_ca_best_distill.pth`。
- 代码/默认配置仍使用 `change_detector.pth` 作为默认文件名；验收时需要显式设置 checkpoint 或复制/重命名。

### 3.2 数据准备

如果有 `annotations.json`：

```bash
python -m modules.change_detection.scripts.train \
  --prepare-only \
  --data-root datasets/LEVIR-MCI \
  --annotation-file annotations.json \
  --prepared-output outputs/change_detection/train.jsonl
```

如果没有 `annotations.json`，脚本会尝试按 LEVIR 风格扫描 `A/`、`B/`、`label/` 文件夹：

```bash
python -m modules.change_detection.scripts.train \
  --prepare-only \
  --data-root datasets/LEVIR-MCI \
  --prepared-output outputs/change_detection/train.jsonl
```

### 3.3 小样本链路检查

```bash
python -m modules.change_detection.scripts.train \
  --train-jsonl outputs/change_detection/train.jsonl \
  --output outputs/change_detection/smoke_change_detector.pth \
  --input-size 256,256 \
  --epochs 1 \
  --batch-size 4 \
  --max-steps 10 \
  --precision fp16
```

如果这一步报错，停止训练并按第 1 节反馈，不要修改代码。

### 3.4 监督基线训练

```bash
python -m modules.change_detection.scripts.train \
  --train-jsonl outputs/change_detection/train.jsonl \
  --val-jsonl outputs/change_detection/val.jsonl \
  --output modules/change_detection/weights/change_detector.pth \
  --best-output outputs/change_detection/change_detector_best.pth \
  --model tinycd \
  --input-size 256,256 \
  --epochs 100 \
  --batch-size 16 \
  --learning-rate 1e-3 \
  --loss focal_dice \
  --class-weights 0.2,0.8 \
  --augment hflip,vflip,rot90 \
  --precision fp16
```

如果验证集划分尚未固定，先不要继续比较不同训练轮次。必须先固定 `train.jsonl`、`val.jsonl` 和 `test.jsonl`，否则 baseline、教师模型和蒸馏模型的指标不可公平比较。

### 3.5 强制蒸馏训练（项目亮点）

第一步，用外部 MCI/Change-Agent 教师导出固定训练划分的 teacher logits。教师仓库和教师 checkpoint 放在本地训练盘，不进 StarVision Git，也不要写死 `/root/autodl-tmp` 之类服务器路径。

示例命令中的 `<TEACHER_REPO>` 和 `<TEACHER_CKPT>` 要替换成本机真实路径：

```bash
python -m modules.change_detection.scripts.export_teacher_logits \
  --train-jsonl outputs/change_detection/train.jsonl \
  --teacher-command "python <TEACHER_REPO>/Multi_change/predict.py --imgA_path {image_t1} --imgB_path {image_t2} --mask_save_path {mask_output}" \
  --teacher-checkpoint <TEACHER_CKPT> \
  --output-jsonl outputs/change_detection/teacher_logits.jsonl \
  --logits-dir outputs/change_detection/teacher_logits \
  --mask-dir outputs/change_detection/teacher_masks
```

第二步，训练蒸馏学生：

```bash
python -m modules.change_detection.scripts.train \
  --train-jsonl outputs/change_detection/train.jsonl \
  --val-jsonl outputs/change_detection/val.jsonl \
  --distill \
  --teacher-logits-jsonl outputs/change_detection/teacher_logits.jsonl \
  --output modules/change_detection/weights/change_detector.pth \
  --best-output outputs/change_detection/change_detector_best_distill.pth \
  --loss focal_dice \
  --class-weights 0.2,0.8 \
  --augment hflip,vflip,rot90 \
  --alpha 0.3 \
  --temperature 4.0 \
  --input-size 256,256 \
  --epochs 100 \
  --batch-size 16 \
  --precision fp16
```

交付时必须同时给出：

- 监督 baseline 指标。
- 教师模型来源、checkpoint 路径说明和导出命令。
- `teacher_logits.jsonl` 的样本数量、固定划分说明和生成日志。
- 蒸馏学生指标，以及与 baseline 的对比表。

### 3.6 验收

```bash
python -m pytest modules/change_detection/tests -q --import-mode=importlib
python scripts/accept_module.py --module change_detection --json
```

评测脚本当前要求传入预测掩码 JSONL 和参考掩码 JSONL：

```bash
python -m modules.change_detection.scripts.evaluate \
  --predictions outputs/change_detection/predictions.jsonl \
  --references outputs/change_detection/references.jsonl \
  --output outputs/change_detection/metrics.json
```

交付前把最优权重放到：

```text
modules/change_detection/weights/change_detector.pth
```

## 4. 队员B：变化描述 `change_captioning`

### 4.1 目标

训练 Qwen2-VL-2B 的 LoRA adapter，输入双时相图像，输出中文或英文变化描述。4090 显存足够时优先 8-bit QLoRA；显存不足再加 `--use-4bit`。

数据集：`datasets/LEVIR-MCI`  
默认输出：`modules/change_captioning/weights/lora_adapter`  
默认 LoRA：rank 64，alpha 128，3 epochs，batch size 4。

当前状态：训练阻塞问题已在 `main` 修复，重点包括 transformers 5.x 下模型类兼容、双图 chat template、图像 token 对齐和真实 generate 输入清理。队员正式训练前必须同步最新 `main`，不要基于旧分支继续训练。

### 4.2 数据准备

```bash
python -m modules.change_captioning.scripts.train \
  --prepare-only \
  --data-root datasets/LEVIR-MCI \
  --annotation-file annotations.json \
  --prepared-output outputs/change_captioning/train.jsonl
```

`train.jsonl` 每行应包含两张图的路径、双图 prompt 和目标 caption。LEVIR-MCI 每对图像的 5 条参考描述都可作为训练样本。

### 4.3 小样本链路检查

```bash
python -m modules.change_captioning.scripts.train \
  --train-jsonl outputs/change_captioning/train.jsonl \
  --base-model models/Qwen2-VL-2B-Instruct \
  --output outputs/change_captioning/smoke_lora_adapter \
  --epochs 1 \
  --batch-size 1 \
  --max-steps 10 \
  --precision 8bit
```

如果本机没有本地基座模型，也可以临时用 `--base-model Qwen/Qwen2-VL-2B-Instruct` 从 HuggingFace 缓存或下载；但正式训练推荐将基座模型放在 `models/Qwen2-VL-2B-Instruct` 或用符号链接指向真实位置。

### 4.4 正式训练

```bash
python -m modules.change_captioning.scripts.train \
  --train-jsonl outputs/change_captioning/train.jsonl \
  --base-model models/Qwen2-VL-2B-Instruct \
  --output modules/change_captioning/weights/lora_adapter \
  --lora-r 64 \
  --lora-alpha 128 \
  --epochs 3 \
  --batch-size 4 \
  --learning-rate 2e-4 \
  --precision 8bit
```

如果 OOM，先不要改代码，改训练参数即可：

```bash
--use-4bit --batch-size 1 --gradient-accumulation-steps 4
```

### 4.5 验收

```bash
python -m pytest modules/change_captioning/tests -q --import-mode=importlib
python scripts/accept_module.py --module change_captioning --json
```

评测需要先生成预测 JSONL，再和参考 JSONL 计算 BLEU-4、METEOR、ROUGE-L、CIDEr-D：

```bash
python -m modules.change_captioning.scripts.evaluate \
  --predictions outputs/change_captioning/predictions.jsonl \
  --references outputs/change_captioning/references.jsonl \
  --output outputs/change_captioning/metrics.json
```

交付目录：

```text
modules/change_captioning/weights/lora_adapter/
```

目录中至少应包含 `adapter_config.json`、adapter 权重和 processor 相关文件。

## 5. 队员C：图像描述 `image_captioning`

### 5.1 目标

训练 Qwen2-VL-2B 的 LoRA adapter，输入单张遥感图像，输出中文或英文图像描述。训练集以 VRSBench Caption 为主，优先保证图像 token、caption 数据转换、QLoRA 训练入口和 JSONL 评测链路稳定。

数据集：`datasets/VRSBench`  
默认输出：`modules/image_captioning/weights/lora_adapter`  
默认 LoRA：rank 64，alpha 128，3 epochs，batch size 4。

第一轮训练结果已交付：

- 训练配置：8-bit QLoRA，3 epochs，batch size 4，learning rate 2e-4，LoRA rank 64 / alpha 128。
- 训练耗时约 7.48 小时，峰值显存约 17.69GB，最终 train loss 约 1.127。
- 评测指标：BLEU-4 0.1324，METEOR 0.4958，ROUGE-L 0.3817，CIDEr 0.2174。
- 当前建议：先做真实权重验收和样例输出整理；除非展示样例明显不稳定，否则不优先重训。

### 5.2 数据准备

准备 VRSBench Caption 训练集：

```bash
python -m modules.image_captioning.scripts.train \
  --prepare-only \
  --dataset VRSBench \
  --data-root datasets/VRSBench \
  --annotation-file VRSBench_train.json \
  --prepared-output outputs/image_captioning/train.jsonl \
  --language en \
  --style detailed
```

准备 VRSBench Caption 验证/评测参考集：

```bash
python -m modules.image_captioning.scripts.train \
  --prepare-only \
  --dataset VRSBench \
  --data-root datasets/VRSBench \
  --annotation-file VRSBench_EVAL_Cap.json \
  --prepared-output outputs/image_captioning/references.jsonl \
  --language en \
  --style detailed
```

当前真实数据转换已在队长本地验证：

```text
VRSBench_train.json -> 20,264 条 caption 样本
VRSBench_EVAL_Cap.json -> 9,350 条 caption 样本
```

### 5.3 小样本链路检查

先只验证 processor 和模型加载：

```bash
python -m modules.image_captioning.scripts.train \
  --train-jsonl outputs/image_captioning/train.jsonl \
  --base-model models/Qwen2-VL-2B-Instruct \
  --output outputs/image_captioning/smoke_lora_adapter \
  --epochs 1 \
  --batch-size 1 \
  --max-steps 10 \
  --precision 8bit \
  --init-only
```

通过后去掉 `--init-only` 跑 10 steps：

```bash
python -m modules.image_captioning.scripts.train \
  --train-jsonl outputs/image_captioning/train.jsonl \
  --base-model models/Qwen2-VL-2B-Instruct \
  --output outputs/image_captioning/smoke_lora_adapter \
  --epochs 1 \
  --batch-size 1 \
  --max-steps 10 \
  --precision 8bit
```

如果本机没有本地基座模型，也可以临时用 `--base-model Qwen/Qwen2-VL-2B-Instruct` 从 HuggingFace 缓存或下载；正式训练推荐将基座模型放在 `models/Qwen2-VL-2B-Instruct` 或用符号链接指向真实位置。

### 5.4 正式训练

```bash
python -m modules.image_captioning.scripts.train \
  --train-jsonl outputs/image_captioning/train.jsonl \
  --base-model models/Qwen2-VL-2B-Instruct \
  --output modules/image_captioning/weights/lora_adapter \
  --language en \
  --style detailed \
  --lora-r 64 \
  --lora-alpha 128 \
  --epochs 3 \
  --batch-size 4 \
  --learning-rate 2e-4 \
  --precision 8bit
```

如果 OOM：

```bash
--use-4bit --batch-size 1 --gradient-accumulation-steps 4
```

### 5.5 验收

```bash
python -m pytest modules/image_captioning/tests -q --import-mode=importlib
python scripts/accept_module.py --module image_captioning --json
python scripts/accept_module.py --module image_captioning --smoke --mock \
  --input-file modules/image_captioning/tests/fixtures/smoke_input.json
```

评测需要先生成预测 JSONL，再和参考 JSONL 计算 BLEU-4、METEOR-style overlap、ROUGE-L、CIDEr-style overlap。`evaluate.py` 已兼容普通 UTF-8 和 UTF-8 BOM JSONL。

```bash
python -m modules.image_captioning.scripts.evaluate \
  --predictions outputs/image_captioning/predictions.jsonl \
  --references outputs/image_captioning/references.jsonl \
  --output outputs/image_captioning/metrics.json
```

关注指标：BLEU-4、METEOR、ROUGE-L、CIDEr。`chair` 当前为 `null` 占位，后续若有对象级幻觉标注再补充。

交付目录：

```text
modules/image_captioning/weights/lora_adapter/
```

目录中至少应包含 `adapter_config.json`、adapter 权重和 processor 相关文件。

## 6. 队员C：视觉问答 `visual_qa`

### 6.1 目标

训练 Qwen2-VL-2B 的 LoRA adapter，输入单张遥感图像和问题，输出简短答案。训练集以 VRSBench VQA 为主，MME-RealWorld RS 作为拒答和多选能力补充。

数据集：`datasets/VRSBench`、`datasets/MME-RealWorld`  
默认输出：`modules/visual_qa/weights/lora_adapter`  
默认 LoRA：rank 64，alpha 128，3 epochs，batch size 4。

第一轮训练结果已交付：

- 训练配置：8-bit QLoRA，1 epoch，batch size 4，learning rate 2e-4，LoRA rank 64 / alpha 128。
- 训练耗时约 9.83 小时，峰值显存约 20.40GB，最终 train loss 约 0.2516。
- 总体 accuracy 约 0.6682，refusal_accuracy 约 0.99997。
- 薄弱题型主要是 direction、size、position、object_category；后续若要二轮优化，优先增加这些题型样本或做题型重加权。

### 6.2 数据准备

准备 VRSBench 训练集：

```bash
python -m modules.visual_qa.scripts.train \
  --prepare-only \
  --dataset VRSBench \
  --data-root datasets/VRSBench \
  --annotation-file VRSBench_train.json \
  --prepared-output outputs/visual_qa/vrsbench_train.jsonl
```

准备 VRSBench VQA 验证/评测参考集：

```bash
python -m modules.visual_qa.scripts.train \
  --prepare-only \
  --dataset VRSBench \
  --data-root datasets/VRSBench \
  --annotation-file VRSBench_EVAL_vqa.json \
  --prepared-output outputs/visual_qa/vrsbench_references.jsonl
```

准备 MME-RealWorld RS：

```bash
python -m modules.visual_qa.scripts.train \
  --prepare-only \
  --dataset MME-RealWorld \
  --data-root datasets/MME-RealWorld \
  --annotation-file annotations.json \
  --prepared-output outputs/visual_qa/mme_train.jsonl
```

合并训练文件：

```bash
cat outputs/visual_qa/vrsbench_train.jsonl outputs/visual_qa/mme_train.jsonl \
  > outputs/visual_qa/train.jsonl
```

如 MME 标注字段包含 `answer_key` 或 `correct_option`，当前准备逻辑会识别；E 选项会转成 refusal 样本。

当前真实 VRSBench 数据转换已在队长本地验证：

```text
VRSBench_train.json -> 85,813 条 VQA 样本
VRSBench_EVAL_vqa.json -> 37,409 条 VQA 样本
```

### 6.3 小样本链路检查

先只验证 processor 和模型加载：

```bash
python -m modules.visual_qa.scripts.train \
  --train-jsonl outputs/visual_qa/train.jsonl \
  --base-model models/Qwen2-VL-2B-Instruct \
  --output outputs/visual_qa/smoke_lora_adapter \
  --epochs 1 \
  --batch-size 1 \
  --max-steps 10 \
  --precision 8bit \
  --init-only
```

通过后去掉 `--init-only` 跑 10 steps。如果报错，停止训练并按第 1 节反馈。

### 6.4 正式训练

```bash
python -m modules.visual_qa.scripts.train \
  --train-jsonl outputs/visual_qa/train.jsonl \
  --base-model models/Qwen2-VL-2B-Instruct \
  --output modules/visual_qa/weights/lora_adapter \
  --language zh \
  --lora-r 64 \
  --lora-alpha 128 \
  --epochs 3 \
  --batch-size 4 \
  --learning-rate 2e-4 \
  --precision 8bit
```

如果 OOM：

```bash
--use-4bit --batch-size 1 --gradient-accumulation-steps 4
```

### 6.5 验收

```bash
python -m pytest modules/visual_qa/tests -q --import-mode=importlib
python scripts/accept_module.py --module visual_qa --json
python scripts/accept_module.py --module visual_qa --smoke --mock \
  --input-file modules/visual_qa/tests/fixtures/smoke_input.json
```

评测需要预测 JSONL 和参考 JSONL：

```bash
python -m modules.visual_qa.scripts.evaluate \
  --predictions outputs/visual_qa/predictions.jsonl \
  --references outputs/visual_qa/references.jsonl \
  --output outputs/visual_qa/metrics.json
```

关注指标：overall accuracy、accuracy_by_type、refusal_accuracy。

交付目录：

```text
modules/visual_qa/weights/lora_adapter/
```

## 7. 队员D：视觉定位 `visual_grounding`

### 7.1 目标

使用冻结共享 Qwen2-VL 视觉编码器缓存图像特征，再训练轻量 `GroundingHead`。目标 Acc@0.5 大于 40%，Acc@0.7 大于 25%，Mean IoU 大于 0.45。

数据集：`datasets/VRSBench` 的 Referring 标注  
默认输出：`modules/visual_grounding/outputs/vrsbench_baseline/grounding_head.pth`  
部署权重：`modules/visual_grounding/weights/grounding_head.pth`  
第二轮推荐训练：100 epochs，batch size 16，fp32，固定验证集保存 best checkpoint。

第一轮训练结果：

- 训练配置：50 epochs，batch size 16，learning rate 1e-4，fp32。
- 训练耗时约 0.83 小时，峰值显存约 3.84GB。
- Acc@0.5 约 0.3411，Acc@0.7 约 0.1417，mean_iou 约 0.3415，uniqueness_accuracy 约 0.9012。
- Acc@0.5、Acc@0.7 和 mean_iou 均未达到目标，必须进行第二轮优化。

### 7.2 数据和特征缓存准备

先 dry-run 看路径：

```bash
python -m modules.visual_grounding.scripts.train --dry-run
```

生成 manifest 并缓存视觉特征：

```bash
python -m modules.visual_grounding.scripts.train \
  --prepare-only \
  --data-root datasets/VRSBench
```

如果修改过数据划分或输出目录，增加：

```bash
--rebuild-manifests --overwrite-cache
```

注意：该模块的特征缓存依赖共享 MLLM 视觉编码器。训练机必须能加载 Qwen2-VL-2B-Instruct。默认全局配置 `mllm_local_files_only=true`，因此离线训练机要提前放好本地模型，或在配置中把 `orchestrator.mllm_model` 指向实际本地模型路径。不要改代码。

### 7.3 小样本链路检查

```bash
python -m modules.visual_grounding.scripts.train \
  --max-train-samples 32 \
  --max-val-samples 16 \
  --epochs 1 \
  --batch-size 8 \
  --num-workers 0
```

### 7.4 正式训练

第二轮先使用更长训练和 best checkpoint 监控。如果代码当前不支持数据增强或 best checkpoint 参数，队员D需要先提交训练代码改动，队长审查合并后再训练。

```bash
python -m modules.visual_grounding.scripts.train \
  --data-root datasets/VRSBench \
  --output-dir modules/visual_grounding/outputs/vrsbench_baseline \
  --epochs 100 \
  --batch-size 16 \
  --learning-rate 5e-5 \
  --precision fp32
```

建议额外做一组对照：

```bash
python -m modules.visual_grounding.scripts.train \
  --data-root datasets/VRSBench \
  --output-dir modules/visual_grounding/outputs/vrsbench_lr1e4 \
  --epochs 100 \
  --batch-size 16 \
  --learning-rate 1e-4 \
  --precision fp32
```

如果第二轮仍低于目标，再评估是否引入 GeoPix 或其他高质量视觉定位教师生成软标签；该步骤需要先补训练代码，不要直接把教师模型产物提交进 Git。

如中断恢复：

```bash
--resume modules/visual_grounding/outputs/vrsbench_baseline/grounding_head_last.pth
```

### 7.5 验收

```bash
python -m pytest modules/visual_grounding/tests -q --import-mode=importlib
python scripts/accept_module.py --module visual_grounding --json
```

评测：

```bash
python -m modules.visual_grounding.scripts.evaluate \
  --checkpoint modules/visual_grounding/outputs/vrsbench_baseline/grounding_head.pth \
  --data-root datasets/VRSBench \
  --output-json outputs/visual_grounding/metrics.json
```

通过后复制部署权重：

```bash
mkdir -p modules/visual_grounding/weights
cp modules/visual_grounding/outputs/vrsbench_baseline/grounding_head.pth \
  modules/visual_grounding/weights/grounding_head.pth
```

交付文件：

```text
modules/visual_grounding/weights/grounding_head.pth
outputs/visual_grounding/metrics.json
modules/visual_grounding/outputs/vrsbench_baseline/training_history.jsonl
```

## 8. 队员D：目标计数 `object_counting`

### 8.1 目标

训练轻量 YOLO-style `TinyObjectDetector`，输入图像和目标类别，输出计数。已完成
VRSBench 人工框监督 baseline 与 yolov8x-obb 教师伪标签蒸馏对比。当前结果显示监督基线优于蒸馏，
因此近期集成展示应优先使用监督基线权重。

数据集：`datasets/VRSBench`，MME-RealWorld RS 作为补充评测或后续扩展  
默认输出目录：`modules/object_counting/outputs`  
部署权重：`modules/object_counting/weights/object_detector.pth`  
默认训练：300 epochs，batch size 32，fp16，输入 640x640。

当前状态：训练链路已跑通并交付两套产物。监督基线 best Accuracy 22.8%、MAE 1.09、RMSE
1.42；蒸馏 best Accuracy 21.3%、MAE 2.21、RMSE 4.12。蒸馏伪标签噪声较大，当前不建议作为默认部署权重。

### 8.2 数据准备

```bash
python -m modules.object_counting.scripts.prepare_data \
  --data-root datasets/VRSBench \
  --output-dir modules/object_counting/outputs
```

如果要重新生成：

```bash
--rebuild
```

### 8.3 强制教师伪标签

教师模型只在训练阶段使用，不进入最终系统。若使用 Ultralytics OBB 教师：

```bash
python -m modules.object_counting.scripts.prepare_data \
  --data-root datasets/VRSBench \
  --output-dir modules/object_counting/outputs \
  --teacher-backend ultralytics_obb \
  --teacher-checkpoint <TEACHER_CKPT> \
  --teacher-confidence 0.25
```

默认伪标签输出：

```text
modules/object_counting/outputs/teacher_pseudo_labels/train_ultralytics_obb.jsonl
```

交付时必须说明教师 checkpoint 来源、伪标签数量、过滤阈值、类别映射和人工框监督 baseline 的对比指标。
当前交付已经包含蒸馏记录，但蒸馏未超过监督基线，因此默认候选应以监督基线 best 为准。

### 8.4 小样本链路检查

```bash
python -m modules.object_counting.scripts.train \
  --data-root datasets/VRSBench \
  --max-train-samples 16 \
  --max-val-samples 8 \
  --epochs 1 \
  --batch-size 4 \
  --num-workers 0
```

### 8.5 监督基线训练

```bash
python -m modules.object_counting.scripts.train \
  --data-root datasets/VRSBench \
  --output-dir modules/object_counting/outputs \
  --epochs 300 \
  --batch-size 32 \
  --learning-rate 1e-3 \
  --precision fp16
```

### 8.6 强制蒸馏训练（项目亮点）

```bash
python -m modules.object_counting.scripts.train \
  --data-root datasets/VRSBench \
  --output-dir modules/object_counting/outputs \
  --teacher-pseudo-manifest modules/object_counting/outputs/teacher_pseudo_labels/train_ultralytics_obb.jsonl \
  --distill-weight 0.5 \
  --count-loss-weight 0.2 \
  --hard-label-weight 1.0 \
  --epochs 300 \
  --batch-size 32 \
  --precision fp16
```

### 8.7 验收

```bash
python -m pytest modules/object_counting/tests -q --import-mode=importlib
python scripts/accept_module.py --module object_counting --json
python scripts/accept_module.py --module object_counting --smoke --mock \
  --input '{"image":"modules/object_counting/tests/fixtures/scene.png","object_type":"building"}'
```

评测：

```bash
python -m modules.object_counting.scripts.evaluate \
  --checkpoint modules/object_counting/outputs/object_detector_best.pth \
  --data-root datasets/VRSBench \
  --output-json outputs/object_counting/metrics.json
```

通过后复制部署权重：

```bash
mkdir -p modules/object_counting/weights
cp modules/object_counting/outputs/object_detector_best.pth \
  modules/object_counting/weights/object_detector.pth
```

关注指标：Accuracy、MAE、RMSE、Precision、Recall。目标 Accuracy 大于 85%，MAE 小于 1.5，RMSE 小于 3.0。

## 9. 训练监控和记录模板

每个模块完成后，在对应 `outputs/<module>/training_summary.json` 写入：

```json
{
  "module": "change_detection",
  "owner": "队员B",
  "git_commit": "<训练所用commit>",
  "dataset": "<数据集和划分说明>",
  "command": "<完整训练命令>",
  "base_model": "<若适用>",
  "teacher": "<若适用>",
  "epochs": 0,
  "batch_size": 0,
  "learning_rate": 0.0,
  "precision": "fp16/8bit/4bit/fp32",
  "best_checkpoint": "<路径>",
  "best_metrics": {},
  "train_time_hours": 0.0,
  "peak_gpu_memory_gb": 0.0,
  "notes": ""
}
```

训练期间建议另开终端监控：

```bash
nvidia-smi -l 1
```

也建议保存一次环境快照：

```bash
python --version > outputs/env_snapshot.txt
python -m pip freeze >> outputs/env_snapshot.txt
nvidia-smi >> outputs/env_snapshot.txt
git rev-parse HEAD >> outputs/env_snapshot.txt
```

## 10. 队长验收清单

每个模块回传后，队长检查：

1. 权重或 adapter 在约定路径。
2. `mock_mode=false` 时不会静默回退随机模型或 mock。
3. 单元测试通过。
4. `scripts/accept_module.py --module <module>` 通过。
5. `scripts/accept_module.py --module <module> --smoke --mock` 覆盖“实例化 -> 注册 -> 输入校验 -> 调用 -> 输出校验”。
6. LoRA 模块必须补真实推理路径验收：`accept_module.py --real` 或等价命令通过，且 `generate()` 不接收 `prompt`、`language`、`style`、`question` 等辅助字段，所有 tensor 已移动到模型设备。
7. 固定验证集指标写入 `metrics.json`。
8. 权重不进入普通 Git 提交。
9. LoRA 模块只保存 adapter，不保存完整 Qwen2-VL 基座。
10. 教师模型、教师 logits、伪标签大文件不进入最终系统。
11. `change_detection` 和 `object_counting` 必须提交蒸馏证据和 baseline 对比：教师 checkpoint 说明、teacher logits 或 pseudo manifest 生成命令、蒸馏训练命令、baseline 对比指标。若蒸馏低于监督基线，必须明确记录原因，并优先采用验证集上更优的权重。
12. 若训练过程中发生过报错，有微信群反馈记录和后续确认记录。

推荐最终集成前运行：

```bash
python -m compileall -q orchestrator shared configs scripts modules
python -m pytest -q --import-mode=importlib
python scripts/run.py --list-tools
```

## 11. 给队员的短指令

你可以直接把下面这段发给对应队员：

```text
请先拉取远端 main，并阅读《星瀚智算全部模块本地 4090 训练方案》和自己模块的 docs/training-results/<module>.md。
队长已将当前 6 个模块训练结果产物统一确认为“第一轮训练结束”标志；这不代表最终效果达标，也不代表可以停止改进。
项目路径以你电脑上的 StarVision clone 路径为准，所有命令都从项目根目录执行。
统一使用 starvision-train 环境，推荐 Python 3.11 + PyTorch 2.8.0/cu128。
第二轮工作重点是默认路径验收、真实推理复测、样例整理和指标改进；具体改进方向由队长和模块负责人后续确认。
如需继续训练或复训，先跑 --dry-run，再跑小样本 1 epoch 或 10 steps，确认无误后再跑全量。
训练或评测过程中只允许调整路径、数据位置和训练参数；一旦出现代码报错，立刻停止并在微信群反馈完整错误栈，不能自行修改代码。
`change_detection` 和 `object_counting` 必须回传蒸馏训练记录和 baseline 对比；如果蒸馏低于监督基线，说明原因并以验证集更优权重作为当前候选。
权重、数据、教师模型和中间 checkpoint 不要提交 Git。
后续每轮改进都要回传最终权重/adapter、metrics.json、training_summary.json 和 3-5 个样例输出。
```
