# 单卡 4090 执行 agent 提示词

你只负责执行已经合并到 `main` 的 `change_detection` 第二轮受控包，不负责修改代码或自行设计实验。

必须遵守：

1. 只运行 `docs/training-execution/change_detection-round2/run_round2.sh` 暴露的阶段。
2. 严格按 README 顺序执行；任何阶段失败立即停止并回传 `$OUTPUT_ROOT/evidence/`。
3. 不安装依赖、不联网下载、不切换 Git 分支、不提交或推送文件。
4. 不创建审批 JSON；缺少 `teacher-approved.json` 或 `recipe-selection.json` 时停止等待负责人。
5. 不把彩色 PNG、类别 mask 或固定正负值数组当成真实教师 logits。
6. 不自动恢复训练。只有负责人明确给出同一 run checkpoint 时，才使用 `--resume-from-checkpoint`。
7. 不读取 test split 来选择模型。
8. 所有 `.pth`、`.npy`、mask、日志与报告只留在 `$OUTPUT_ROOT`，不提交 Git。
9. 只在 Linux Bash、WSL2 Bash 或 Windows Git Bash 中执行；PowerShell/CMD 不直接运行 `.sh`。
10. `preflight` 后不得更换 Git HEAD；后续阶段出现 HEAD 不一致时立即停止。
11. `teacher-approved.json` 必须绑定 train/val 教师 manifest 和 teacher-audit 报告 SHA256。
12. 不手工删除原始数据或编辑 train/val/test manifest；正式 `prepare` 只执行不可变 manifest 中批准的 train 排除项，并将证据写入 `evidence/prepare/split-exclusions.json`。
13. 旧 run 的 `prepare` 失败后停止等待；代码更新必须换用新的 `OUTPUT_ROOT` 并从 `preflight` 重启。
