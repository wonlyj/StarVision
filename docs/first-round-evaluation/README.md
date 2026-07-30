# 第一轮真实权重测评

本目录记录 2026-07-10 在队长本机完成的第一轮真实权重测评与系统验收证据。
它证明当前代码、默认权重路径和真实数据集能够完成端到端推理；不表示所有模块的质量指标已经达标或已具备比赛提交条件。

> **历史基线**：五个模块已经完成第二轮部署，当前生产结论以
> `../second-round-evaluation/README.md` 为准。本目录不改写、不删除，用于第一轮对比和追溯。

## 范围

- 所有模块均使用 `mock_mode=false`，并使用 `modules/*/weights/` 下的实际交付权重。
- `object_counting` 固定使用监督基线 `object_detector_best.pth`，不加载教师模型，也不混用蒸馏权重。
- 测评样本来自 LEVIR-MCI、Levir-CC 和 VRSBench 的验证/测试或官方 EVAL 标注；固定随机种子为 `20260710`。
- 模块按顺序单独运行，切换模块时释放共享 MLLM 与 CUDA 缓存，适配 RTX 5060 8GB 专用显存。

## 产物说明

- `environment.json`：Python、PyTorch、CUDA、GPU 和解释器环境快照。
- `<module>.json`：样本数、权重 SHA256、全部可计算指标、推理时长、吞吐与资源采样。
- `samples/<module>.md`：每个模块 8 对真实推理预测与真实标注，图像均以项目相对路径引用。
- `system_acceptance.json`：真实 INT4 Qwen2-VL 调度下的六个单任务和一个组合任务验收。
- `acceptance/image_captioning.json`：未参加本次第二轮的图像描述默认路径真实验收。
- `summary.md`：可快速阅读的测评结论。

不提交模型权重、数据集、临时清单、特征缓存、完整预测掩码或大体积原始输出。

## 复现

在项目根目录，先激活本机 `starvision` 环境，再执行：

```bash
python -B scripts/first_round_evaluation.py --module all --sample-examples 8
python -B scripts/first_round_system_acceptance.py --case all
```

## 指标边界

- 图像描述的 `CHAIR` 需要对象词表；当前 VRSBench caption EVAL 标注只提供自然语言参考描述，因此保持为不可测，而不是填入伪数值。
- VQA 的拒答准确率需要拒答标注；当前 `VRSBench_EVAL_vqa.json` 未提供该字段，因此保持为不可测。
- 变化描述、图像描述的 BLEU、METEOR、ROUGE-L、CIDEr 系列沿用仓库现有轻量实现；报告将其作为本项目第一轮可复现口径，不等同于外部评测服务器分数。

## 当前结论

第一轮系统真实链路通过；本节结论只代表 2026-07-10 基线。五模块第二轮已完成，详见
`../second-round-evaluation/summary.md`。
