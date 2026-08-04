# 场景分类与语义分割 Round 1 — 跨平台受控训练包

本包同时控制 `scene_classification` 和 `semantic_segmentation` 的路线 A/B 实验。代码合并到
`main` 后才允许训练；当前仓库不包含数据、Qwen、MiT-B0 或训练权重。

## 机器分工

- Windows 4090D：路线 A（A0，冻结 Qwen 离线特征 + 极小任务头）。
- Linux 4090D：路线 B（B0 冻结 MiT-B0；B1 仅解冻最后一级）。
- B2 联合交替训练暂缓；先完成独立 A0/B0/B1，再人工选择一个共享编码器。

## 数据目录

```text
datasets/
├─ NWPU-RESISC45/<45个类别目录>/*.jpg
└─ POTSDAM/
   ├─ train/images_1024
   ├─ train/masks_1024
   └─ test/{images_1024,masks_1024,masks_1024_RGB}
```

P0 `POTSDAM/train/masks_1024` 已包含 `4_12` 和 `6_7` 的 288 张修复标签。准备阶段只读审计
该副本并在 `OUTPUT_ROOT/data` 生成清单，不再要求训练机携带原始 participant 标签。

## 启动

Linux：

```bash
export STARVISION_PYTHON=/opt/conda/envs/starvision/bin/python
bash docs/training-execution/scene-segmentation-round1/run_linux.sh preflight \
  --machine-config /srv/configs/scene-segmentation-linux.toml
```

Windows PowerShell：

```powershell
$env:STARVISION_PYTHON = 'D:\anaconda3\envs\starvision\python.exe'
powershell -ExecutionPolicy Bypass -File `
  docs\training-execution\scene-segmentation-round1\run_windows.ps1 `
  preflight --machine-config D:\configs\scene-segmentation-windows.toml
```

## 固定阶段

两台机器首先分别运行 `preflight` 和 `prepare`。路线 A 对两个任务各增加一次 `cache`：
场景分类缓存会在导出时完成固定的 token 均值池化，只保存每图一个向量；语义分割保留空间
token 网格。缓存按样本独立分片保存，避免每个 epoch 重复运行 Qwen 视觉塔。

```text
preflight → prepare → cache(A) → smoke → screen → train → evaluate → finalize
```

每条命令只执行一个阶段。正式训练前先回传 smoke/screen 证据，由负责人决定是否继续。

### Windows 路线 A

```powershell
run_windows.ps1 prepare --machine-config <config>
run_windows.ps1 cache --machine-config <config> --task scene
run_windows.ps1 cache --machine-config <config> --task segmentation
run_windows.ps1 smoke --machine-config <config> --task scene --route a --candidate A0
run_windows.ps1 smoke --machine-config <config> --task segmentation --route a --candidate A0
run_windows.ps1 screen --machine-config <config> --task scene --route a --candidate A0
run_windows.ps1 screen --machine-config <config> --task segmentation --route a --candidate A0
```

### Linux 路线 B

先对本地 MiT-B0 目录生成规范化身份，并把输出的
`canonical_tree_sha256` 填入机器 TOML 的
`runtime.segformer_model_tree_sha256`。受控 `preflight` 会同时检查模型声明、
SegFormer B0 的层数/隐藏维度和完整配置权重树哈希：

```bash
$STARVISION_PYTHON docs/training-execution/scene-segmentation-round1/model_tree_identity.py \
  /srv/models/nvidia-mit-b0
```

```bash
run_linux.sh prepare --machine-config <config>
run_linux.sh smoke --machine-config <config> --task segmentation --route b --candidate B0
run_linux.sh screen --machine-config <config> --task segmentation --route b --candidate B0
run_linux.sh smoke --machine-config <config> --task segmentation --route b --candidate B1
run_linux.sh screen --machine-config <config> --task segmentation --route b --candidate B1
run_linux.sh smoke --machine-config <config> --task scene --route b --candidate B0
run_linux.sh screen --machine-config <config> --task scene --route b --candidate B0
run_linux.sh smoke --machine-config <config> --task scene --route b --candidate B1
run_linux.sh screen --machine-config <config> --task scene --route b --candidate B1
```

`smoke`、`screen` 固定使用种子 42；每个候选必须先完成自己的 smoke，之后才能 screen；
正式 `train` 必须已有该候选的 screen 证据。`train` 会使用完整 epoch 数。
`evaluate/finalize` 还必须传入本轮
`--run-dir`。具体路径由 `evidence/<stage>/stage_result.json` 给出。

如果要把另一系统独立序列化的同候选产物作为结构参考，`finalize` 可附加
`--reference-inventory <artifact_inventory.json>`。它只强制比较 tensor 名称、形状、
dtype、numel 与有限值，不要求两个 `.pth` 的字节数或 SHA256 相同。

## 恢复与跨系统口径

- 仅 `smoke/screen/train` 接受 `--resume-from-checkpoint`。
- 检查点必须匹配代码、数据清单、模型结构和训练参数形成的 run identity。
- 恢复使用 `torch.load(map_location="cpu")`，再分别恢复 CUDA RNG。
- 不强制 Windows/Linux 独立保存的 `.pth` 文件大小或 SHA256 相等。
- 同一文件跨机器复制时必须保持 SHA256；独立序列化产物使用参数名、形状、dtype、numel 和有限值检查。
- 包内文本哈希先统一 CRLF/LF，避免仅因换行符停止训练。
