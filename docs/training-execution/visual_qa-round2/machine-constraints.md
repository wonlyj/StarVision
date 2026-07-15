# Linux RTX 4090 机器约束

推荐用容器或挂载权限强制执行边界：

```bash
docker run --rm --gpus '"device=0"' --network none \
  -v <STARVISION_ROOT>:/workspace/StarVision:ro \
  -v <VRSBENCH_ROOT>:/datasets/VRSBench:ro \
  -v <QWEN_ROOT>:/models/Qwen2-VL-2B-Instruct:ro \
  -v <OUTPUT_ROOT>:/outputs/visual_qa-round2:rw \
  -w /workspace/StarVision <approved-image> \
  bash docs/training-execution/visual_qa-round2/run_round2.sh preflight
```

- 单卡必须是 NVIDIA GeForce RTX 4090 24 GiB；不要暴露其他 GPU。
- 镜像预装批准的 Python、PyTorch、Transformers、PEFT、bitsandbytes、Pillow 和项目依赖；
  禁止 pip/conda 安装与联网下载。
- 不提供 Git 写权限、Git 凭据、sudo、编辑器或源码写挂载。
- 仓库、VRSBench、Qwen2-VL 基座均只读；OUTPUT_ROOT 位于仓库外且独立可写。
- 设置 PYTHONDONTWRITEBYTECODE=1；输出卷预留每个活跃训练 run 的三个 step checkpoint、
  三个 adapter、37,409 条预测、完整日志和每秒 GPU CSV 所需空间；不得清理失败 run 的 evidence。
- 无容器时也必须用文件系统权限实现同等只读边界；口头提示不能替代权限控制。
