# visual_grounding Linux 4090 机器约束

提示词只能降低误操作概率，真正的边界必须由文件系统和容器权限实现。

## 推荐挂载

```bash
docker run --rm --gpus all \
  -v <STARVISION_ROOT>:/workspace:ro \
  -v <OUTPUT_ROOT>:/workspace/modules/visual_grounding/outputs:rw \
  -v <APPROVAL_ROOT>:/approvals:ro \
  -w /workspace \
  -e APPROVAL_ROOT=/approvals \
  <approved-training-image> \
  bash docs/training-execution/visual-grounding-round2/run_round2.sh <stage...>
```

- 仓库、数据集、模型和审批目录只读；只有 output 根目录可写。
- 阶段 A 可以不挂载审批目录；replicate/evaluate 必须挂载。
- 镜像预装固定 Python、PyTorch、Transformers 和项目依赖；agent 不得 `pip install`。
- 不提供 Git 凭据、sudo 或代码编辑任务。
- 设置 `PYTHONDONTWRITEBYTECODE=1`、`HF_HUB_OFFLINE=1`。
- 人工确认输出卷容量足够；不得删除旧证据腾空间。

## 中断恢复权限

agent 不得自行决定恢复。负责人确认 checkpoint 和失败证据后，给出包含显式 `--resume`
的完整 wrapper 命令。禁止从 output 根之外、其他候选、其他 seed 或旧协议 checkpoint 恢复。
