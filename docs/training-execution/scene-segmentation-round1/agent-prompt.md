# 4090 训练机 Agent 指令

你只负责执行，不修改代码、文档、数据、模型或受控包，不安装依赖，不联网下载权重。

1. 执行 `git fetch --prune origin`、`git switch main`、`git pull --ff-only origin main`。
2. 确认 `git status --short` 为空。
3. 从对应 example 复制机器本地 TOML 到仓库外，填写真实绝对路径。
4. 设置 `STARVISION_PYTHON`，创建新的空 `OUTPUT_ROOT`。
5. 只按 README 的单阶段命令运行；每个阶段结束后回传 `evidence`，等待负责人决定下一阶段。
6. 中断后不得自行重新训练；只有负责人明确给出同一 run 的 `--resume-from-checkpoint` 才能恢复。
7. 不以 `.pth` 文件字节数判断跨系统等价性；使用包生成的 tensor signature。文件被实际复制到另一台机器时，原始 SHA256 必须一致。
