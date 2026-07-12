# Linux 4090 机器约束

提示词只能降低偏离概率；真正的防控应尽量让训练机 agent 无法写入源码。

## 推荐：容器只读挂载

将仓库、数据集和模型挂载为只读，只将 output 根目录挂载为可写。示意：

```bash
docker run --rm --gpus all \
  -v <STARVISION_ROOT>:/workspace:ro \
  -v <OUTPUT_ROOT>:/workspace/modules/visual_grounding/outputs:rw \
  -w /workspace \
  <approved-training-image> \
  bash docs/training-execution/visual-grounding-round2/run_round2.sh prepare
```

容器镜像必须预装批准的 Python、PyTorch、Transformers、bitsandbytes 和项目依赖；训练 agent
不得在容器内 `pip install` 或联网下载。

## 无容器时的最低约束

1. 使用独立、干净的 main 工作树；训练前和训练后执行 `git status --porcelain`。
2. 设置 `PYTHONDONTWRITEBYTECODE=1`，避免源码目录生成无关字节码。
3. 将数据集和模型目录设为只读；仅 output 根目录对训练用户可写。
4. 不向训练 agent 提供 Git 凭据，不提供 sudo，不提供可修改项目代码的编辑任务。
5. 每个阶段都通过 `run_round2.sh` 启动；脚本会在前后检查 Git 身份与工作区状态。

## 输出目录容量

完整冻结视觉特征缓存、离线增强图像、三个 seed 的 checkpoint、日志和完整 val JSON 可能需要数十 GB。
训练前由人工确认 `<OUTPUT_ROOT>` 所在卷有充足余量；容量不足时停止，不得删除已有证据或数据集以腾空间。
