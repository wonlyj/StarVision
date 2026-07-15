# object_counting Linux 4090 机器约束

```bash
docker run --rm --gpus all \
  -v <STARVISION_ROOT>:/workspace:ro \
  -v <HOST_OUTPUT_ROOT>:/workspace/modules/object_counting/outputs/round2/<run-id>:rw \
  -v <HUMAN_APPROVAL_ROOT>:/approvals:ro \
  -v <TEACHER_INPUT_ROOT>:/teacher-input:ro \
  -w /workspace \
  -e OUTPUT_ROOT=/workspace/modules/object_counting/outputs/round2/<run-id> \
  -e APPROVAL_ROOT=/approvals \
  -e TEACHER_MANIFEST=/teacher-input/<manifest>.jsonl \
  -e TEACHER_METADATA=/teacher-input/<metadata>.json \
  <approved-training-image> \
  bash docs/training-execution/object-counting-round2/run_round2.sh <stage...>
```

- 仓库、VRSBench、MME、教师输入和审批目录只读；仅新 OUTPUT_ROOT 可写。
- 镜像预装固定 Python、PyTorch 和项目依赖；不得 `pip install` 或联网下载。
- 不提供 Git 凭据、sudo 或代码编辑能力。
- 设置 `PYTHONDONTWRITEBYTECODE=1`、`HF_HUB_OFFLINE=1`。
- 磁盘不足立即停止，不删除已有证据、数据或 checkpoint。
- 人工批准恢复后才可执行 wrapper 的 `--resume`；禁止直接调用 train.py 恢复。
