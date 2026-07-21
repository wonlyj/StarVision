# change_detection 第二轮训练机约束

1. 单卡 NVIDIA RTX 4090 或 4090D，CUDA 环境在无卡阶段提前装好，有卡阶段禁止临时升级依赖。
2. 必须提供 `torch`、`torchvision`、`timm`、`einops`、`numpy`、`Pillow` 和项目测试依赖。
3. `DATA_ROOT`、`TEACHER_REPO`、`TEACHER_CHECKPOINT` 和 Git 代码作为只读输入；只允许 `$OUTPUT_ROOT` 写入。
4. 训练机使用最新 `main` 且工作区干净，不允许现场 checkout、rebase、commit、push 或修改代码。
5. 网络默认关闭；禁止在训练脚本中下载模型、数据或 wheel。
6. 教师权重、teacher logits、学生 checkpoint、预测 mask 和日志不提交 Git。
7. 训练中断立即保留证据，不自动选择 checkpoint 重试；恢复命令必须由负责人给出。
8. test split 不参与超参数、checkpoint 或 recipe 选择。最终 test 评测由队长另行授权。
9. 支持 Linux Bash、WSL2 Bash 和 Windows Git Bash；Windows PowerShell/CMD 不直接执行本包的 `.sh`。
10. Windows Git Bash 可用 `PYTHON_BIN` 指向 Windows `python.exe`；WSL2 必须使用 WSL2 内的 Linux Python。
11. `preflight` 将当前 Git HEAD 绑定到 `$OUTPUT_ROOT/run-git-head.txt`，后续阶段必须保持同一 HEAD。
12. 正式 `prepare` 保留 val/test，只从生成的 train manifest 排除不可变 manifest 批准的 4 个内容重复样本；不得修改 `DATA_ROOT` 原始文件。
13. `prepare` 失败后不得在同一 `OUTPUT_ROOT` 上换代码重跑；更新 `main` 后必须使用新的 run 目录并从 `preflight` 开始。
