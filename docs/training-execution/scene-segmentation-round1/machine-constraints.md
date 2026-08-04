# 训练机约束

- 单卡 NVIDIA RTX 4090/4090D，显存至少 22,000 MiB；不强制精确 GPU 商品名。
- 使用项目批准的 Python 环境；训练机禁止临时 `pip/conda install`。
- 数据、Qwen 基座和 MiT-B0 预训练目录视为只读输入。
- 每个代码/配置身份使用一个新的空 `OUTPUT_ROOT`；失败目录保留，不跨身份恢复。
- 原生 Windows 使用 `run_windows.ps1`；Linux 使用 `run_linux.sh`。
- 机器配置必须声明 `runtime.assigned_route`；Windows 默认 `a`，Linux 默认 `b`，控制器拒绝跨路线误启动。
- 允许 CUDA、驱动和框架小版本差异，但必须记录；结构、数据和检查点兼容性错误必须终止。
- `nvidia/mit-b0` 仅作本地训练输入，不提交权重；正式报告记录来源、版本、哈希和许可审查。
