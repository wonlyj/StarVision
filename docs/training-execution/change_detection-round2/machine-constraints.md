# change_detection 第二轮训练机约束

1. 单卡 NVIDIA RTX 4090 或 4090D，CUDA 环境在无卡阶段提前装好，有卡阶段禁止临时升级依赖。
2. 必须提供 `torch`、`torchvision`、`timm`、`einops`、`numpy`、`Pillow` 和项目测试依赖。
3. `DATA_ROOT`、`TEACHER_REPO`、`TEACHER_CHECKPOINT` 和 Git 代码作为只读输入；只允许 `$OUTPUT_ROOT` 写入。
4. 训练机使用最新 `main` 且工作区干净，不允许现场 checkout、rebase、commit、push 或修改代码。
5. 网络默认关闭；禁止在训练脚本中下载模型、数据或 wheel。
6. 教师权重、teacher logits、学生 checkpoint、预测 mask 和日志不提交 Git。
7. 训练中断立即保留证据，不自动选择 checkpoint 重试；恢复命令必须由负责人给出。
8. test split 不参与超参数、checkpoint 或 recipe 选择。最终 test 评测由队长另行授权。
