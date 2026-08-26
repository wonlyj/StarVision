# disaster_assessment 第一轮机器约束

## 12 GB 开发路径

- 仅用于 CPU/mock 测试、共享 Qwen token 缓存、小批量 R1 头训练、4-bit LoRA 干运行或小样本验证；
- 建议 batch size 1、gradient accumulation 4，冻结完整 Qwen，禁止联合解冻；
- 12 GB 机器的成功只证明开发可执行性，不构成正式资源验收或生产放行证据；
- 峰值超过 8 GB 的系统硬口径时不得宣称满足部署目标，即使本机仍可运行。

## 24 GB 正式训练路径

- 推荐单卡 24 GB（例如 RTX 4090），只暴露一张 GPU；
- 仓库、数据、许可审批、Qwen 基座只读，只有仓库外 RUN_OUTPUT_DIR 可写；
- 环境预装锁定版本的 Python、PyTorch、Transformers、PEFT、bitsandbytes、Pillow、NumPy 和 PyYAML；
- 禁止联网、pip/conda 安装、Git 凭据、sudo 和源码写权限；
- 输出空间须容纳 token cache、step checkpoint、head bundle、LoRA adapter、预测、评测与 GPU 日志；
- 正式资源报告必须记录基础 Qwen 实例数、增量参数、峰值显存、推理耗时和失败状态。

容器或文件系统权限应强制这些边界。口头约定不能替代只读挂载和独立输出卷。
