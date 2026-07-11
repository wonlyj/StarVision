# visual_grounding 第二轮：4090 受控训练执行包

本目录用于把已合并的 visual_grounding 第二轮工程方案复制到 Linux RTX 4090 训练机。
它把训练机 agent 限定为**训练执行器**：只能运行获批矩阵，不能开发、调参扩展、改代码或提交 Git。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `immutable-manifest.json` | 不可变训练协议：代码身份、固定数据、筛选矩阵、3-seed 与验收要求。 |
| `run_round2.sh` | Linux 执行器：预检、缓存、训练、归档、完整 val 和 GPU 采样。 |
| `agent-prompt.md` | 直接提供给训练机 agent 的严格提示词。 |
| `machine-constraints.md` | 推荐的只读源码/仅输出可写机器约束。 |
| `final-selection.template.json` | 筛选结束后由人工填写并批准的最终配置文件。 |
| `SHA256SUMS` | 执行包的 SHA256 校验和；复制后先核验。 |

## 四层防控

1. **提示词**：agent-prompt 明确训练机 agent 不是开发者。
2. **不可变执行清单**：manifest 固定代码提交、数据划分、增强、候选矩阵、阶段门禁和证据字段。
3. **机器约束**：推荐容器中将源码、数据和模型挂载为只读，仅将 output 挂载为可写。
4. **证据回传**：每次运行自动保存 Git 身份、命令、配置快照、训练日志、GPU 资源样本、checkpoint 哈希和完整 val JSON。

## 训练阶段

### 阶段 A：一次性准备与筛选

1. 从 main 开始，已验证的第二轮训练提交必须为当前 HEAD 的祖先，且 manifest 锁定的关键训练源码、全局配置与共享视觉运行时内容必须一致；工作区必须干净。
2. 运行 `prepare`，一次性生成固定 fit/dev、固定增强和共享特征缓存。
3. 仅使用 `seed=42` 分别运行 `lr=5e-5`、`1e-4`、`2e-4`。
4. 只比较固定 dev 的 composite 分数；**agent 不得自行选择最终学习率**。

### 阶段 B：人工选择后复现

人工审阅三个筛选目录后，将选中的学习率、批准人和 manifest SHA 写入
`<OUTPUT_ROOT>/final_selection.json`。随后才允许运行：

- 选中学习率的 `seed=3407`、`seed=20260710`；
- `seed=42` 的筛选结果若配置完全一致，可作为第三次复现；
- 三个 seed 分别在完整官方 val 上评测；
- 资源测量与分层指标随完整 val JSON 一起归档。

## 4090 最小启动步骤

```bash
cd <STARVISION_ROOT>
(cd docs/training-execution/visual-grounding-round2 && sha256sum -c SHA256SUMS)

export PYTHON_BIN=<4090训练环境python>
export DATA_ROOT=<STARVISION_ROOT>/datasets/VRSBench
export OUTPUT_ROOT=<STARVISION_ROOT>/modules/visual_grounding/outputs/vrsbench_round2
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

chmod +x docs/training-execution/visual-grounding-round2/run_round2.sh
docs/training-execution/visual-grounding-round2/run_round2.sh prepare
docs/training-execution/visual-grounding-round2/run_round2.sh screen 5e-5
docs/training-execution/visual-grounding-round2/run_round2.sh screen 1e-4
docs/training-execution/visual-grounding-round2/run_round2.sh screen 2e-4
```

`OUTPUT_ROOT` 必须位于 `modules/visual_grounding/outputs/` 下；执行器会拒绝其他写入位置。

执行完筛选后停止并回传证据；不要直接进入 `replicate`。

人工批准后，复制并填写模板：

```bash
cp docs/training-execution/visual-grounding-round2/final-selection.template.json \
  "$OUTPUT_ROOT/final_selection.json"
```

然后仅能执行获批学习率的剩余两个 seed，并对三个 seed 做完整 val：

```bash
docs/training-execution/visual-grounding-round2/run_round2.sh replicate 3407
docs/training-execution/visual-grounding-round2/run_round2.sh replicate 20260710
docs/training-execution/visual-grounding-round2/run_round2.sh evaluate screen <approved-lr> 42
docs/training-execution/visual-grounding-round2/run_round2.sh evaluate replicate <approved-lr> 3407
docs/training-execution/visual-grounding-round2/run_round2.sh evaluate replicate <approved-lr> 20260710
```

## 禁止事项

- 禁止改动任何代码、配置、文档、测试、Git 历史或模型架构。
- 禁止安装依赖、联网下载模型、替换数据集、生成伪标签或扩大参数搜索空间。
- 禁止用官方 val 选择学习率，禁止用 smoke 指标作为正式结果。
- 禁止提交、推送、合并或重置 Git。
- 任何 shape、Schema、参数、缓存、OOM 或数据异常：立即停止该运行并回传完整证据。
