# change_captioning Round 2 训练机约束

## 1. 机器角色

训练机 agent 只能执行已评审的 `run_round2.sh`，不能承担开发、调试或实验设计工作。发现实现缺陷时必须停止并回传证据。

## 2. 硬件

- 单卡 NVIDIA RTX 4090 或 RTX 4090D。
- 可见 GPU 数必须为 1；禁止自动切换到其他 GPU 或多卡训练。
- `nvidia-smi` 报告显存至少 23,500 MiB。
- 训练显存达到 22,528 MiB 视为越界并停止。
- `OUTPUT_ROOT` 启动前至少 80 GiB 可用空间。
- GPU 采样间隔固定为 1 秒，记录利用率、显存、功耗、温度和时间戳。

## 3. 只读输入

以下路径必须存在，内容必须与 immutable manifest 一致，并对 agent 只读：

- StarVision Git 工作树中的跟踪文件；
- `models/Qwen2-VL-2B-Instruct/`；
- `datasets/LEVIR-MCI-dataset/`；
- `modules/change_captioning/weights/lora_adapter/`；
- `$APPROVAL_ROOT/`。

允许 Git 工作树自身位于只读挂载；唯一例外是被 `.gitignore` 覆盖且单独挂载为可写的 `$OUTPUT_ROOT`。不得通过 chmod、ACL、重新挂载、复制后替换或软链接绕过只读约束。

基础模型必须逐项匹配 immutable manifest 的运行时关键文件清单，包括权重、index/config、tokenizer、processor、chat template 和 generation config。`README.md`、`LICENSE`、`.gitattributes` 与 `configuration.json` 属于分发元数据，允许因 Hugging Face/ModelScope 打包方式不同而出现或缺失，但执行入口必须把完整目录清单写入 preflight evidence。训练机 agent 不得自行把其他文件归类为“元数据”，也不得在任一关键文件不匹配时继续。

## 4. 唯一可写位置

```text
modules/change_captioning/outputs/round2/<run-id>/
```

要求：

- `<run-id>` 是新的、此前不存在的目录；
- 不得写入 `weights/`、`models/`、`datasets/`、`docs/`、`configs/`、`shared/`、`scripts/` 或 `.git/`；
- 临时文件、cache、prepared JSONL、预测、日志和 checkpoint 必须全部重定向到该目录；
- `HF_HOME`、`TRANSFORMERS_CACHE`、`TORCH_HOME`、`TMPDIR` 和 `XDG_CACHE_HOME` 必须指向该目录下的 cache/tmp 子目录；
- 失败后保留目录且不覆盖。默认使用新 `OUTPUT_ROOT`；只有人工审查批准、wrapper 校验通过的同 run 完整 Trainer checkpoint 可以在原目录追加 `resume_###` 证据。

## 5. 网络与依赖

- 网络禁用；`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。
- 禁止 `pip install`、`conda install`、apt、源码构建或下载 wheel。
- 禁止修改 `PYTHONPATH` 注入训练机临时代码。
- Python 可执行文件由管理员通过 `$PYTHON_BIN` 指定，必须是项目批准环境。
- preflight 记录 Python、torch、CUDA、transformers、peft、bitsandbytes、Pillow 和 jsonschema 版本。
- 依赖缺失或版本不满足时停止，不得安装。

## 6. Git 与代码身份

- 训练机必须位于 `main`，且 manifest 的最小 revision 是其祖先。
- 工作区必须无 tracked/untracked 变更；被忽略的输入资源和 `$OUTPUT_ROOT` 除外。
- 所有锁定代码路径的 Git object 必须匹配 manifest。
- 不允许 checkout、merge、rebase、commit、push、stash、修改 Git 配置或历史。
- manifest 当前 `ready=false` 时，任何训练阶段都必须拒绝。

## 7. 数据约束

- 正式数据源固定为 `datasets/LEVIR-MCI-dataset`；其 change-captioning 标注与 LEVIR-CC 口径兼容。
- 只读取不可分割的 `LevirCCcaptions.json` 元数据文件和 `images/{train,val}/{A,B}`；test 图像不得挂载给 agent，或必须由权限明确拒绝。
- train 内部 fit/dev 必须按 image pair、按 `changeflag` 分层，五条 caption 不得跨集合。
- split seed `20260710`、augmentation seed `3407`、model seeds `42/17/73` 分开记录。
- 本轮 augmentation policy 固定为 `none`。
- test split 访问即失败；不得以抽样、排错或 smoke-test 为由读取 test 图像。

## 8. 进程与失败约束

- 同一 `$OUTPUT_ROOT` 同时最多一个 `run_round2.sh` 进程。
- 不允许后台遗留训练进程；阶段退出时必须终止 GPU monitor。
- shell 必须启用 `set -Eeuo pipefail`。
- 非零退出、信号、NaN、OOM、磁盘不足或 GPU 越界均写 failure evidence 后停止。
- 不允许自动重试。代码、数据、shape、Schema、参数或身份错误必须修复执行包并使用新输出目录。
- 机器/GPU/进程中断只有在负责人提供显式 `run_round2.sh <stage> --resume-from-checkpoint <same-run-checkpoint>` 命令后才可恢复；agent 不得自行发现、选择或替换 checkpoint。
- 恢复 checkpoint 必须位于同一候选输出目录并含 Trainer、optimizer、scheduler、RNG 与 adapter/model 状态；配置快照必须一致，原失败证据只追加不覆盖。
- `run_round2.sh` 必须用 `flock` 拒绝同一 `$OUTPUT_ROOT` 的第二个并发进程。

## 9. 审批目录

- `$APPROVAL_ROOT` 由训练机管理员控制并对 agent 只读。
- agent 不能生成、编辑、复制覆盖或删除 selection JSON。
- H1/H2/H3 分别要求 `capacity-selection.json`、`hyperparameter-selection.json`、`checkpoint-selection.json`。
- 审批文件必须绑定当前 immutable manifest SHA256；否则拒绝。
