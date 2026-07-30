# change_detection supervised seed42 真实推理样例

以下八条沿用第一轮固定样例 ID，来自第二轮 1,333 条 val 第一次重复推理。输入路径相对
项目根目录；预测 mask 文件保留在 Git 忽略的 `.evaluation-artifacts/`，本文记录其 SHA256
和逐样例 change IoU，便于验证但不把临时 mask 提交到仓库。

| ID | 推理耗时 | GT change 像素 | 预测 change 像素 | 交集 | 并集 | IoU-change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `val_000002` | 6.1109 ms | 2,496 | 2,134 | 1,313 | 3,317 | 0.395840 |
| `val_000032` | 5.5494 ms | 1,501 | 4,249 | 1,195 | 4,555 | 0.262349 |
| `val_000035` | 4.6136 ms | 2,944 | 7,920 | 1,783 | 9,081 | 0.196344 |
| `val_000042` | 4.2672 ms | 8,602 | 8,638 | 6,376 | 10,864 | 0.586892 |
| `val_000048` | 4.3172 ms | 663 | 714 | 496 | 881 | 0.562997 |
| `val_000050` | 4.3320 ms | 0 | 5,141 | 0 | 5,141 | 0.000000 |
| `val_000056` | 4.6368 ms | 6,137 | 5,479 | 4,841 | 6,775 | 0.714539 |
| `val_000061` | 4.0310 ms | 0 | 51 | 0 | 51 | 0.000000 |

每条样例的输入结构均为：

```text
image_t1: datasets/LEVIR-MCI/LEVIR-MCI-dataset/images/val/A/<ID>.png
image_t2: datasets/LEVIR-MCI/LEVIR-MCI-dataset/images/val/B/<ID>.png
ground_truth_mask: datasets/LEVIR-MCI/LEVIR-MCI-dataset/images/val/label/<ID>.png
```

| ID | 预测 mask SHA256 |
| --- | --- |
| `val_000002` | `aaf7f42fe88b34595a7db07bb7ed3d3ea8cfcb3f7890e744c14814c05f8d699c` |
| `val_000032` | `e8877ace8dd92a2b9df369833d5e34abb1cff6edbeebcf940b1242b11c689b57` |
| `val_000035` | `974af12ccf6fc6937f874ca0b4cb1da5c94c8f9ac0341482cbff7b8d2e4110de` |
| `val_000042` | `4e74e66a2ad4541620817a29c7312be2a58b9be89cbd312dfda1350b81dd33d1` |
| `val_000048` | `a37c2da04a0b7729e4cecce806444ee30a94462c6e1a531d4edaa67a8210700b` |
| `val_000050` | `aa79cdb2eeb516197c9c4199ac033340c562c4a6a0e91acc0e384707401404e5` |
| `val_000056` | `4210144ccf9052d359ba8b5801dde1595cc43fd4726d0c26cc13b780cbd4837c` |
| `val_000061` | `c71d76f86aacc456e708bbd9700b1afe2ef29d596794f0ac0018685fb44a4d7f` |

无变化样例的 IoU-change 在并集非零时为 0；这两条样例揭示了假阳性，不应只展示高分样例。
