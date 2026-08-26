# disaster_assessment

双时相灾害检测与评估模块。主架构为“共享 Qwen 视觉骨干 + 双时相灾害适配器 +
分类/分割证据头 + 灾害 LoRA”：同一份共享基座特征同时服务灾种分类、受影响区域分割、
建筑损伤分级与证据约束报告，不另行加载第二套视觉骨干。

## 当前状态

- 模块 Schema、实现、mock、训练/评测脚本、后端能力目录和前端工作台已经接入。
- Fake Worker 可验证双时相提交、三类 Artifact 和报告展示闭环，但不能证明模型效果。
- 真实 head checkpoint 与灾害 LoRA 尚未交付，Real Worker 的灾害模块预检会明确失败。
- 正式数据许可、事件级划分和真实标注审计仍处于 R0 门禁；尚未执行真实训练，也没有可发布指标。

## 目录

```text
configs/          模块默认配置与训练阶段配置
scripts/          数据准备、训练和评测入口
src/              双时相适配器、证据头、运行时与指标
tests/            合同、模型、数据、训练、评测与执行包测试
weights/          受控部署权重位置（不提交真实权重）
```

## 本地验证

```powershell
python -m pytest modules/disaster_assessment/tests -q

python modules/disaster_assessment/scripts/train.py `
  --config modules/disaster_assessment/configs/default.yaml `
  --stage heads --dry-run

python modules/disaster_assessment/scripts/train.py `
  --config modules/disaster_assessment/configs/default.yaml `
  --stage lora --dry-run

python modules/disaster_assessment/scripts/evaluate.py `
  --config modules/disaster_assessment/configs/default.yaml `
  --dry-run

python scripts/accept_module.py --module disaster_assessment
```

`--dry-run` 只检查合同、身份和执行路径，不读取真实样本、不产生模型指标。正式执行前必须使用
[`docs/training-execution/disaster-assessment-round1/`](../../docs/training-execution/disaster-assessment-round1/README.md)
关闭 R0，并把所有训练输出写到仓库外目录。

## 运行时合同

输入要求两张已配准、时间顺序明确的图像，角色分别为 `image_t1` 和 `image_t2`。主要输出包括：

- 灾种候选、主灾种和置信度；低置信度保留 `unknown`；
- 受影响区域二值索引掩膜；
- 五级建筑损伤索引掩膜；
- 受空间证据约束的中英文报告与质量警告。

后端会将模块内部 Base64 图像转成受 Session 保护的
`disaster_affected_mask`、`disaster_damage_mask` 和 `disaster_assessment_overlay` Artifact。
浏览器只消费受控 `download_url`，不得读取服务器路径或自行重绘掩膜。

部署配置必须同时提供共享 Qwen 基座、灾害 head checkpoint 和灾害 LoRA adapter。三个模型身份
必须写入结果；任一文件缺失、身份不一致或输出证据矛盾时都不能降级为成功结果。

## 设计事实源

- [模块设计](../../docs/modules/disaster-assessment.md)
- [输入输出 Schema](../../docs/schemas/disaster-assessment.md)
- [Web 请求映射](../../docs/api-request-mapping.md)
- [第一轮执行包](../../docs/training-execution/disaster-assessment-round1/README.md)
