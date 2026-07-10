# 第一轮真实权重模块测评汇总

## 环境

- Python: `3.11.15`
- PyTorch: `2.11.0+cu128`
- CUDA: `12.8`
- GPU: `NVIDIA GeForce RTX 5060`

## 模块结果

| 模块 | 状态 | 样本数 | 主要指标 |
| --- | --- | ---: | --- |
| `change_detection` | pass | 200 | iou_background=0.93261; iou_road=0.0; iou_building=0.0; miou=0.31087 |
| `change_captioning` | pass | 30 | bleu_4=0.573331; meteor=0.744602; rouge_l=0.730522; cider_d=0.634767 |
| `image_captioning` | pass | 30 | bleu_4=0.16125; meteor=0.457333; rouge_l=0.353555; cider=0.238774 |
| `visual_qa` | pass | 48 | accuracy=0.666667; accuracy_by_type={'image': 1.0, 'object category': 0.5, 'object color': 0.5, 'object direction': 0.25, 'object existence': 0.75, 'object position': 0.75, 'object quantity': 0.5, 'object shape': 0.75, 'object size': 0.75, 'reasoning': 0.25, 'rural or urban': 1.0, 'scene type': 1.0}; refusal_accuracy=None; refusal_status=not_computable: VRSBench_EVAL_vqa.json has no refusal labels |
| `visual_grounding` | pass | 100 | acc_at_0.5=0.38; acc_at_0.7=0.2; mean_iou=0.348227; uniqueness_accuracy=0.92 |
| `object_counting` | pass | 200 | accuracy=0.255; mae=1.045; rmse=1.426534; precision=0.253012 |

详细指标、资源记录和真实推理样本对见同目录 JSON 与 `samples/`。

## 系统验收

`system_acceptance.json` 状态为 `pass`。本机以 INT4 方式加载本地 Qwen2-VL，六个单任务和一个“变化检测 + 变化描述”组合任务均成功完成计划、路由和真实模块推理。

英文 VQA 案例首次被 MLLM 误规划为带自依赖的变化任务；调度器现会拒绝违反执行契约的 MLLM 计划并回退到已有规则计划，最终已正确路由到 `visual_qa` 并成功执行。

## 质量结论

系统可运行不等于指标达标。本轮结果需要队员重点复查并推进第二轮：

- `change_detection`：200 个样本的 MIoU 为 `0.310870`，道路和建筑 IoU 均为 `0.0`，与交付说明中的训练指标存在显著差异，优先复核标签编码、checkpoint 语义和训练/评测预处理一致性。
- `visual_grounding`：Acc@0.5 为 `0.380000`、Mean IoU 为 `0.348227`，仍低于既定目标。
- `object_counting`：监督基线在 200 个样本上 Accuracy 为 `0.255000`、MAE 为 `1.045000`，需要继续提升检测和计数质量。
- `visual_qa`：总体 Accuracy 为 `0.666667`；本次分层样本中 direction 与 reasoning 均为 `0.25`，应作为第二轮重点。
- `image_captioning` 与 `change_captioning` 已可完成真实文本生成和当前仓库口径的指标计算；仍需在更大固定验证集和统一官方评测协议下复测。
