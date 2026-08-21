# 训练指南 — QLoRA 量化微调

> **版本**: v1.3
> **创建日期**: 2026年6月  
> **适用范围**: 队员B/C/D 的 MLLM 模块训练（变化描述、图像描述、视觉问答）

---

## 冻结训练归档与新轮次入口

本指南的 QLoRA 内容适用于 MLLM/LoRA 模块及开发期参考。五个模块的第二轮训练已经完成；
对应目录现为历史冻结归档。复现已完成轮次时，必须从
[`training-execution/README.md`](training-execution/README.md) 进入对应冻结包，并在恢复其记录的
历史源码身份后执行：

- `docs/training-execution/change_detection-round2/README.md`
- `docs/training-execution/change_captioning-round2/README.md`
- `docs/training-execution/visual_qa-round2/README.md`
- `docs/training-execution/visual-grounding-round2/README.md`
- `docs/training-execution/object-counting-round2/README.md`

这些执行包固定数据划分、训练矩阵、只读源码/仅输出可写边界和人工最终选型门禁。它们不要求
当前 `main` 继续等于旧源码 Blob。基于当前代码发起新训练时，应创建新的版本化执行包并重新
冻结身份，而不是修改旧包。当前结果见 `docs/second-round-evaluation/`；小样本 smoke 或本文
示例不能替代受控流程。

---

## 目录

1. [为什么需要量化训练](#1-为什么需要量化训练)
2. [4-bit vs 8-bit 选型](#2-4-bit-vs-8-bit-选型)
3. [环境准备](#3-环境准备)
4. [模型加载](#4-模型加载)
5. [LoRA 配置](#5-lora-配置)
6. [完整训练脚本](#6-完整训练脚本)
7. [分模块训练适配](#7-分模块训练适配)
8. [训练后：保存与推理](#8-训练后保存与推理)
9. [常见问题排查](#9-常见问题排查)
10. [参考命令速查](#10-参考命令速查)

---

## 1. 为什么需要量化训练

### 全量微调的困境

```
全量微调 2B 模型:
  FP16 模型权重:           4.2 GB
  AdamW 优化器状态:        8.4 GB  (momentum + variance, 各 4 字节/参数)
  梯度:                    4.2 GB
  激活值 (batch=4):        2.0 GB
  ─────────────────────────────────
  合计:                  ~19 GB

  → RTX 4090 (24GB) 勉强能跑，但只剩 5GB 给 batch 和序列长度
  → 训练 3 个模块意味着 3 份独立权重 × 19GB = 完全不可行
```

### QLoRA 的方案

```
8-bit QLoRA 训练 2B 模型:
  8-bit 模型权重:           2.5 GB  ← 冻结，只占显存不更新
  LoRA adapter (FP16):      0.08 GB ← 仅这 20M 参数可训练
  LoRA 优化器状态:           0.24 GB
  LoRA 梯度:                0.08 GB
  激活值 (batch=4):          2.0 GB
  ─────────────────────────────────
  合计:                    ~5 GB

  → RTX 4090 上还剩 19GB，batch 可以开到 16
  → 3 个模块的 LoRA adapter 各 40MB，互不冲突
```

### 核心原理

```
┌─────────────────────────────────────────────┐
│              原始线性层 (冻结)                │
│                                             │
│   输入 x (dim=d)                             │
│       │                                     │
│       ▼                                     │
│   ┌──────────────────────┐                  │
│   │  W₀ (冻结, 8-bit)     │  ← 不更新梯度    │
│   │  d × d, 占 2.5GB     │                  │
│   └──────────┬───────────┘                  │
│              │                               │
│              │  +  ← 残差连接                │
│              │                               │
│   ┌──────────┴───────────┐                  │
│   │  ΔW = B × A          │  ← 只训练这俩     │
│   │  A: d × r (FP16)     │     r=64, ~80MB  │
│   │  B: r × d (FP16)     │                  │
│   └──────────────────────┘                  │
│              │                               │
│              ▼                               │
│         输出 h = W₀x + BAx                    │
│                                             │
│   梯度只流过 B 和 A，W₀ 始终冻结              │
└─────────────────────────────────────────────┘
```

---

## 2. 4-bit vs 8-bit 选型

| 维度 | 8-bit (LLM.int8()) | 4-bit (NF4) |
|------|-------------------|-------------|
| 模型显存 | ~2.5 GB | ~1.5 GB |
| 训练总显存 (batch=4) | **~5 GB** | ~3 GB |
| 精度损失 | **几乎无 (<0.01%)** | 极小 (<0.1%) |
| 推理质量 | 等同 FP16 | 略低于 FP16 |
| bitsandbytes 配置 | `load_in_8bit=True` | `load_in_4bit=True` + 额外参数 |
| 适用场景 | **精度优先**（推荐） | 极致省显存 |

### 本项目推荐策略

```
变化描述 (change_captioning)    → 8-bit LoRA (文本质量敏感)
图像描述 (image_captioning)     → 8-bit LoRA (文本质量敏感)
视觉问答 (visual_qa)            → 8-bit LoRA (答案精度敏感)
变化检测 (change_detection)     → FP16 直接训练 (仅 5M 参数)
目标计数 (object_counting)      → FP16 直接训练 (仅 5M 参数)
视觉定位 (visual_grounding)     → FP16 (20M, 约占 0.3GB)
```

> 如果你有 RTX 3090 (24GB) 或更小的卡 (12-16GB)，三个 LoRA 模块可改用 4-bit — 见 [§6](#6-完整训练脚本) 的备选配置。

---

## 3. 环境准备

### 3.1 创建虚拟环境

```bash
conda create -n starvision python=3.11 -y
conda activate starvision
```

所有队员先激活自己机器上的 `starvision` 环境。所有 `pip`、训练和评测命令必须通过目标
环境的 `python -m ...` 执行，避免把依赖
安装到系统 Python。

### 3.2 安装依赖

```bash
python -m pip install -r requirements.txt
python -m pip check
```

负责人环境已验证的核心运行栈（2026-06-24）：

| 组件 | 版本 |
|------|------|
| Python | 3.11 |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| transformers | 5.12.1 |
| bitsandbytes | 0.49.2 |
| peft | 0.19.1 |
| accelerate | 1.14.0 |
| GPU | NVIDIA GeForce RTX 5060 8GB |

`datasets` 等训练依赖必须在训练前单独验证；不能因为推理模型加载成功就认定
QLoRA 训练环境完整。

### 3.3 验证安装

```python
import torch
import transformers
import bitsandbytes as bnb
from peft import LoraConfig, get_peft_model

print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# 验证 8-bit 是否可用
assert bnb.__version__ >= "0.41.0", "bitsandbytes 版本过低"
print("✅ 环境就绪")
```

---

## 4. 模型加载

### 4.1 8-bit 加载（推荐）

```python
import torch
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
    BitsAndBytesConfig,
)

# ── 8-bit 量化配置 ──
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
)

# ── 加载模型 ──
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct",          # HuggingFace model id
    # 或本地路径: "/path/to/Qwen2-VL-2B-Instruct"
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)

# ── 加载处理器 ──
processor = Qwen2VLProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
```

### 4.2 4-bit 加载（备选，显存紧张时使用）

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,   # 二次量化
    bnb_4bit_quant_type="nf4",        # NormalFloat4，精度比普通 4-bit 高
)
# 其余加载代码与 8-bit 完全相同
```

### 4.3 加载后的显存检查

```python
def print_memory():
    gb = 1024**3
    allocated = torch.cuda.memory_allocated() / gb
    reserved = torch.cuda.memory_reserved() / gb
    print(f"GPU 显存: 已分配 {allocated:.1f} GB | 已预留 {reserved:.1f} GB")

print_memory()
# 8-bit 预期: 已分配 ~2.5 GB  | 已预留 ~3.0 GB
# 4-bit 预期: 已分配 ~1.5 GB  | 已预留 ~2.0 GB
```

---

## 5. LoRA 配置

### 5.1 推荐参数

```python
from peft import LoraConfig, get_peft_model, TaskType
from peft import prepare_model_for_kbit_training

lora_config = LoraConfig(
    r=64,                    # 秩 — 越大表达能力越强，越大越重
    lora_alpha=128,          # 缩放因子，通常 r × 2
    target_modules=[         # Qwen2 架构中需要插入 LoRA 的线性层
        "q_proj",            # 自注意力 Q 投影
        "k_proj",            # 自注意力 K 投影
        "v_proj",            # 自注意力 V 投影
        "o_proj",            # 自注意力输出投影
        "gate_proj",         # SwiGLU 门控
        "up_proj",           # SwiGLU 上投影
        "down_proj",         # SwiGLU 下投影
    ],
    lora_dropout=0.1,        # 轻微 dropout
    task_type=TaskType.CAUSAL_LM,
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 20,185,088 || all params: 2,020,185,088 || trainable%: 0.999%
```

### 5.2 LoRA 秩 (r) 的影响

| r | 可训练参数 | adapter 大小 | 适用场景 |
|---|-----------|-------------|---------|
| 16 | ~5M | ~10 MB | 快速实验、资源极紧张 |
| 32 | ~10M | ~20 MB | 变化描述（简单句式） |
| **64** | **~20M** | **~40 MB** | **推荐默认值** |
| 128 | ~40M | ~80 MB | 图像描述（长文本生成） |
| 256 | ~80M | ~160 MB | VQA 推理密集任务 |

> 建议：先用 r=64 训练一轮，评测后根据精度决定是否提高。r=128 对比 r=64 通常只有 0.5-1% 的提升。

### 5.3 验证模块命名

为了与调度中心的 Tool Registry 兼容，LoRA adapter 保存的目录名应与 `module_name` 对应：

```python
# 推荐的 adapter 命名
ADAPTER_PATHS = {
    "change_captioning": "modules/change_captioning/weights/lora_adapter",
    "image_captioning":  "modules/image_captioning/weights/lora_adapter",
    "visual_qa":         "modules/visual_qa/weights/lora_adapter",
}
```

---

## 6. 完整训练脚本

以下是一个完整的 8-bit + LoRA 训练脚本骨架，适用于变化描述 / 图像描述 / VQA 三个模块。

```python
"""
train_lora.py — 通用 LoRA 微调脚本
用法: python train_lora.py --module change_captioning --data_path ./data/
"""
import argparse
import torch
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from datasets import load_dataset
import os

# ═════════════════════════════════════════
# 配置
# ═════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument("--module", type=str, required=True,
                    choices=["change_captioning", "image_captioning", "visual_qa"])
parser.add_argument("--model_id", type=str,
                    default="Qwen/Qwen2-VL-2B-Instruct")
parser.add_argument("--data_path", type=str, required=True)
parser.add_argument("--output_dir", type=str, default="./weights")
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--gradient_accumulation", type=int, default=4)
parser.add_argument("--learning_rate", type=float, default=2e-4)
parser.add_argument("--num_epochs", type=int, default=3)
parser.add_argument("--lora_r", type=int, default=64)
parser.add_argument("--use_4bit", action="store_true",
                    help="使用 4-bit 替代 8-bit（显存紧张时开启）")
parser.add_argument("--resume_from", type=str, default=None,
                    help="从已有 adapter 继续训练")
args = parser.parse_args()

# ═════════════════════════════════════════
# 1. 量化配置
# ═════════════════════════════════════════
if args.use_4bit:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    print("使用 4-bit (NF4) 量化")
else:
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    print("使用 8-bit (LLM.int8()) 量化")

# ═════════════════════════════════════════
# 2. 加载模型
# ═════════════════════════════════════════
model = Qwen2VLForConditionalGeneration.from_pretrained(
    args.model_id,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)

# ═════════════════════════════════════════
# 3. 注入 LoRA
# ═════════════════════════════════════════
lora_config = LoraConfig(
    r=args.lora_r,
    lora_alpha=args.lora_r * 2,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.1,
    task_type=TaskType.CAUSAL_LM,
)

model = prepare_model_for_kbit_training(model)

if args.resume_from:
    # 从已有 adapter 继续训练
    from peft import PeftModel
    model = PeftModel.from_pretrained(
        model,
        args.resume_from,
        is_trainable=True,
    )
    print(f"从 {args.resume_from} 恢复训练")
else:
    model = get_peft_model(model, lora_config)

model.print_trainable_parameters()
print(f"显存: {torch.cuda.memory_allocated()/1024**3:.1f} GB")

# ═════════════════════════════════════════
# 4. 加载数据（按模块类型）
# ═════════════════════════════════════════
def load_and_prepare_data(module_name, data_path):
    """各模块的数据加载逻辑"""
    if module_name == "change_captioning":
        # LEVIR-MCI: 双时相图像 + 5条参考描述
        dataset = load_dataset("json", data_files=data_path)
        # 数据格式见 docs/modules/change-captioning.md §3
    elif module_name == "image_captioning":
        # VRSBench Caption: 单图像 + 详细描述
        dataset = load_dataset("json", data_files=data_path)
    elif module_name == "visual_qa":
        # VRSBench VQA: 图像 + 问题 + 答案
        dataset = load_dataset("json", data_files=data_path)
    return dataset

dataset = load_and_prepare_data(args.module, args.data_path)

# ═════════════════════════════════════════
# 5. 训练参数
# ═════════════════════════════════════════
training_args = TrainingArguments(
    output_dir=f"{args.output_dir}/{args.module}",
    per_device_train_batch_size=args.batch_size,
    gradient_accumulation_steps=args.gradient_accumulation,
    learning_rate=args.learning_rate,
    num_train_epochs=args.num_epochs,
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,              # 只保留最近 2 个 checkpoint
    bf16=torch.cuda.is_bf16_supported(),
    fp16=not torch.cuda.is_bf16_supported(),
    gradient_checkpointing=True,      # 节省激活显存
    optim="paged_adamw_8bit",        # 8-bit 优化器，进一步省显存
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    remove_unused_columns=False,
    report_to="tensorboard",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
)

# ═════════════════════════════════════════
# 6. 开始训练
# ═════════════════════════════════════════
trainer.train()

# ═════════════════════════════════════════
# 7. 保存 LoRA adapter
# ═════════════════════════════════════════
adapter_path = f"modules/{args.module}/weights/lora_adapter"
os.makedirs(adapter_path, exist_ok=True)
model.save_pretrained(adapter_path)
print(f"✅ LoRA adapter 已保存: {adapter_path}")
print(f"   大小: ~{sum(p.numel() for p in model.parameters() if p.requires_grad) * 2 / 1024**2:.0f} MB")
```

### 运行命令

```bash
# 8-bit 训练（默认）
python train_lora.py --module change_captioning --data_path ./data/levir_mci_train.json

# 4-bit 训练（显存不够时）
python train_lora.py --module image_captioning --data_path ./data/vrsbench_caption.json --use_4bit

# 从 checkpoint 恢复
python train_lora.py --module visual_qa --data_path ./data/vrsbench_vqa.json --resume_from ./weights/visual_qa/checkpoint-1000
```

---

## 7. 分模块训练适配

### 7.1 变化描述 (change_captioning)

- **训练数据**: LEVIR-MCI 双时相图像对
- **输入格式**: `<image_t1><image_t2>请描述这两张遥感图像之间的变化。`
- **输出格式**: 自然语言变化描述文本
- **LoRA rank**: r=64（句式相对固定）

### 7.2 图像描述 (image_captioning)

- **训练数据**: VRSBench Caption
- **输入格式**: `<image>请详细描述这张遥感图像。`
- **输出格式**: 3-7 句详细描述（目标 50 词以上）
- **LoRA rank**: r=64~128（长文本生成建议 r=128）
- **数据预处理提示**: VRSBench 描述已通过人工验证，可直接使用

### 7.3 视觉问答 (visual_qa)

- **训练数据**: VRSBench VQA + MME-RealWorld RS
- **输入格式**: `<image>问题：{question}`
- **输出格式**: 简短答案（单词/短语）
- **LoRA rank**: r=64（答案短，低秩足够）
- **特殊处理**: MME-RealWorld 的 E 选项（拒答）机制
- **训练提示**: 平衡 VRSBench（10 类分项）和 MME-RealWorld（含 E 选项）的样本比例

### 7.4 独立模块（不需要量化训练）

这三个模块参数量小，直接 FP16 训练：

```python
# 变化检测 — 无量化
from modules.change_detection.src.module import ChangeDetectionModule
module = ChangeDetectionModule({"device": "cuda:0", "precision": "fp16"})
# 蒸馏训练见 docs/modules/change-detection.md §4

# 目标计数 — 无量化
# 见 docs/modules/object-counting.md §5

# 视觉定位 — 无量化
# 见 docs/modules/visual-grounding.md §4
```

---

## 8. 训练后：保存与推理

### 8.1 训练产出物

```
训练完成后的产物:
  modules/<module>/weights/lora_adapter/
  ├── adapter_config.json     ← LoRA 配置 (r, alpha, target_modules)
  ├── adapter_model.safetensors  ← LoRA 权重 (~40MB)
  └── README.md               ← 训练日志摘要

注意: 不保存完整模型（基座 Qwen2-VL-2B 已有，无需重复）
```

训练产物交付时必须同时提供:

```text
outputs/<module>/metrics.json
outputs/<module>/training_summary.json
3-5 个样例输出
完整训练命令和 Git commit
```

训练产物放入 `modules/<module>/weights/` 只表示本地可验收或最终发布候选，不表示可以进入普通 Git。权重、adapter、teacher logits、soft masks、pseudo labels、数据集和中间 checkpoint 仍由 `.gitignore` 排除；最终是否使用 Git LFS、Release 附件或外部分发由队长统一决定。

### 8.2 推理时加载

```python
from shared.mllm_runtime import get_shared_mllm_handle

handle = get_shared_mllm_handle(
    module_config,
    adapter_name="change_captioning",
    adapter_path=(
        "modules/change_captioning/weights/lora_adapter"
    ),
)

processor = handle.processor
inputs = processor(
    text="请描述变化",
    images=[img_t1, img_t2],
    return_tensors="pt",
)
outputs = handle.generate(**inputs)
```

`change_captioning`、`image_captioning` 和 `visual_qa` 必须使用共享句柄。句柄第一次使用
时加载基座，之后只切换 adapter；不要在模块内再次调用
`Qwen2VLForConditionalGeneration.from_pretrained()`。

训练产物交付后，队长必须执行真实权重/adapter 验收，不能只看 mock smoke:

```bash
python scripts/accept_module.py \
  --module <module> \
  --real \
  --input-file modules/<module>/tests/fixtures/smoke_input.json \
  --output docs/<round>-evaluation/<module>/post-replacement-acceptance.json
```

验收标准:

- `generate()` 不接收 `prompt`、`language`、`style`、`question` 等辅助字段。
- processor 输出的 tensor 必须移动到真实模型设备。
- `mock_mode=false` 时缺权重/adapter 必须明确失败，不能静默回退 mock。
- 验收报告必须写入对应轮次评测目录，并由训练结果文档引用。

### 8.3 蒸馏模块交付要求

`change_detection` 和 `object_counting` 是本项目蒸馏重点模块。训练结果必须包含 teacher 使用记录
和 baseline 对比；如果蒸馏没有超过监督基线，应记录失败原因，并优先采用验证集上更优的权重:

```text
teacher checkpoint 来源
teacher logits / soft masks / pseudo labels 生成命令
蒸馏训练命令
baseline vs distill 指标对比
teacher 产物保存位置说明
```

teacher 权重、teacher logits、soft masks、pseudo labels 和中间训练输出不进入普通 Git。

### 8.4 未达标训练闭环

队长可将当前训练产物登记为“第一轮训练结束”，但这不等于最终效果达标。如果第一轮训练没有达到训练方案目标，不能只登记“已训练结束”而忽略质量问题；模块负责人必须给出闭环:

```text
问题归因: 数据 / 参数 / 代码 / 模型容量 / teacher 质量
下一轮动作: 重训 / 调参 / 增强 / 代码修复 / 蒸馏
验收指标: 下一轮要提升的主指标和阈值
风险说明: 是否需要队长侧配置、数据或调度配合
```

队长在 `docs/training-results/<module>.md` 中记录闭环状态，直到指标达标或明确调整目标。

### 8.5 合并为 INT4（部署优化，可选）

如果需要在推理时进一步减小显存，可以将训练好的 LoRA 与 8-bit 基座合并后转 INT4：

```python
# 1. 合并 LoRA 到基座
merged = model.merge_and_unload()

# 2. 保存为 FP16
merged.save_pretrained("./merged_model")

# 3. 用 auto-gptq 或 bitsandbytes 重新量化为 INT4
# （此步骤在训练服务器上完成，产物 ~1.5GB）
```

---

## 9. 常见问题排查

### 9.1 bitsandbytes 报错

```bash
# Windows: 需要 Visual C++ 运行时
# 确认 DLL 路径正确
python -c "import bitsandbytes; print(bitsandbytes.__version__)"

# Linux: 确认 CUDA 版本匹配
nvcc --version
```

### 9.2 显存不足 (Out of Memory)

```
现象: CUDA out of memory. Tried to allocate X MiB

排查顺序:
  1. 减小 batch_size:                 --batch_size 2
  2. 增大 gradient_accumulation:      --gradient_accumulation 8
  3. 开启 gradient_checkpointing:     (脚本中默认已开启)
  4. 改用 4-bit:                      --use_4bit
  5. 降低 LoRA rank:                  --lora_r 32
  6. 减少 target_modules（去掉 gate/up/down）
```

### 9.3 训练 loss 不下降

```
检查列表:
  □ learning_rate 是否过高/过低？  2e-4 是推荐起点
  □ LoRA alpha 是否匹配 r？       alpha = r × 2
  □ 数据是否正确格式化？           检查 processor 输出
  □ 是否误冻了 adapter？          确认 model.print_trainable_parameters()
```

### 9.4 加载 adapter 时 shape mismatch

```
原因: 训练时和推理时的 LoRA config 不一致

解决:
  1. 检查训练时保存的 adapter_config.json
  2. 确保 target_modules 列表完全相同
  3. 确保 r 和 lora_alpha 一致
```

---

## 10. 参考命令速查

```bash
# ── 训练 ──

# 变化描述 (8-bit)
python train_lora.py --module change_captioning --data_path ./data/levir_mci_train.json --lora_r 64

# 图像描述 (8-bit, 高秩)
python train_lora.py --module image_captioning --data_path ./data/vrsbench_caption_train.json --lora_r 128

# 视觉问答 (8-bit)
python train_lora.py --module visual_qa --data_path ./data/vrsbench_vqa_train.json --lora_r 64

# 显存不足时 (4-bit)
python train_lora.py --module image_captioning --data_path ./data/vrsbench_caption_train.json --use_4bit

# ── 验证 ──

# 检查 trainable parameters
python -c "
from peft import LoraConfig
cfg = LoraConfig(r=64, lora_alpha=128, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
print(f'LoRA rank=64 → ~20M trainable params')
"

# 检查显存
python -c "import torch; print(f'{torch.cuda.memory_allocated()/1024**3:.1f} GB')"

# ── 监控 ──

# 启动 TensorBoard
tensorboard --logdir ./weights --port 6006

# 查看 GPU 使用率
watch -n 1 nvidia-smi
```

---

> **相关文档**:
> - [接口规范](interface-spec.md)
> - [系统资源估算](../系统资源估算与可行性分析.md)
> - [变化检测模块设计](modules/change-detection.md) — 蒸馏训练
> - [视觉定位模块设计](modules/visual-grounding.md) — 跨任务迁移
> - [目标计数模块设计](modules/object-counting.md) — 蒸馏训练
