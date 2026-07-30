# change_detection 第二轮改进说明

> 状态（2026-07-31）：**已执行的历史策略**。supervised seed42 已获批准并部署，distill
> seed17 保留为对比证据；当前结果见 `docs/second-round-evaluation/change_detection/`。

## 模块口径

学生 TinyCD-Lite 只做二分类：`background/change`。LEVIR-MCI 原始标签 `0/128/255` 映射为 `0/1/1`。道路和建筑类别只存在于 Change-Agent 教师内部，不作为学生部署输出。

## 第一轮问题

- 旧链路把教师彩色 PNG 转灰度，再变成固定 `+5/-5`，属于硬伪标签而非真实 logits 蒸馏。
- 三类教师与学生类别语义未明确，旧训练可能把类别轴错误对应。
- 分割 KL 使用 `batchmean`，损失随像素数放大。
- 评测允许重复 ID 覆盖和缺失 ID 跳过，并使用易被全背景样本抬高的逐样本平均。
- 训练 checkpoint 缺少 optimizer、RNG 和批次位置，无法严格续训。

## 第二轮修复

- 从 Change-Agent 的 `seg_pre` 直接导出 float32 `[3,H,W]` 原始 logits。
- 在温度空间使用 `logsumexp(road, building)` 合成教师变化概率，学生仍保持二分类轻量结构。
- KL 改为类别维求和后对 batch/空间像素取平均，再乘 `T^2`。
- 数据、teacher manifest 和评测 manifest 全部 fail-closed：重复、缺失、额外、非法标签、NaN/Inf 和 shape 错误直接失败。
- 指标基于全数据集混淆矩阵，主指标为 change F1，同时报告 change IoU、recall 和 mIoU。
- checkpoint 保存完整训练状态和 manifest SHA256，支持同一实验严格恢复。
- 新增数据审计、教师审计、预测入口和第二轮受控执行包。

## 训练决策

先训练监督基线，再导出和审计教师。教师 Gate 通过后只进行短跑筛选；由负责人根据同一验证集的严格指标选择监督或蒸馏 recipe。最终 recipe 使用种子 `42/17/73` 复现。test split 不用于选择。

权重、教师 logits、数据、预测 mask 和日志全部留在本地或 AutoDL，不提交 Git。
