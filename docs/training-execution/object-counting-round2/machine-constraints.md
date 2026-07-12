# Linux 4090 机器约束

提示词不能替代文件系统与 Git 前检。训练机应将仓库、数据集、模型和教师输入挂载为只读；仅将本执行包指定的 `OUTPUT_ROOT` 挂载为可写。

```bash
docker run --rm --gpus all \
  -v <STARVISION_ROOT>:/workspace:ro \
  -v <HOST_OUTPUT_ROOT>:/workspace/modules/object_counting/outputs/round2/<run-id>:rw \
  -v <HUMAN_APPROVAL_ROOT>:/approvals:ro \
  -e PYTHON_BIN=/opt/approved-python/bin/python \
  -e DATA_ROOT=/workspace/datasets/VRSBench \
  -e OUTPUT_ROOT=/workspace/modules/object_counting/outputs/round2/<run-id> \
  -e APPROVAL_ROOT=/approvals \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 \
  -w /workspace <approved-training-image> \
  bash docs/training-execution/object-counting-round2/run_round2.sh prepare
```

容器镜像必须预装批准的 Python、CUDA PyTorch、Pillow、PyYAML、jsonschema、torchvision 和项目依赖。训练 agent 不得 `pip install`、联网下载、获取教师权重或生成伪标签。

教师审计/蒸馏阶段另将批准的教师 manifest 与 metadata 挂载为只读，例如 `-v <TEACHER_INPUT_ROOT>:/teacher-input:ro`，并传入 `TEACHER_MANIFEST=/teacher-input/<manifest>.jsonl` 与 `TEACHER_METADATA=/teacher-input/<manifest>.metadata.json`。不得在容器内生成或覆盖教师输入。`/approvals` 同样必须只读；批准 JSON 由容器外的人工写入。

无容器时，至少执行：

1. 使用独立、干净且处于 `main` 的工作树；每个阶段前后检查 `git status --porcelain`。
2. 设置 `PYTHONDONTWRITEBYTECODE=1`，数据/模型/教师输入均只读。
3. 只允许向 `modules/object_counting/outputs/round2/` 写入；磁盘不足时停止，不删除旧证据或数据集。
4. 所有阶段只能通过 `run_round2.sh` 启动；不得把命令拆开或替换参数。
5. 每阶段保存 Git 身份、不可变 manifest 哈希、配置快照、GPU CSV、日志、checkpoint 哈希和 postflight Git 状态。
