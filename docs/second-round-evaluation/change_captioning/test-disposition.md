# 变化描述第二轮现有测试项处置

处置日期：2026-07-30

## 原始失败

最小复现命令：

```powershell
python -m pytest `
  'modules\change_captioning\tests\test_round2.py::test_execution_package_never_hashes_test_images_and_checks_dev_size' `
  'modules\change_captioning\tests\test_round2.py::test_base_model_distribution_metadata_is_evidence_only' `
  -q --import-mode=importlib
```

修复前连续两次均为 `2 failed`：

1. 测试只在 `run_round2.sh` 中查找 train/val 路径；
2. 测试只在 `run_round2.sh` 中查找旧函数名
   `verify_base_model_inventory_policy` 和旧错误文本。

## 根因

最近一次执行包重构把资源校验实现迁移到了
`docs/training-execution/change_captioning-round2/control_utils.py`：

- `run_round2.sh` 调用 `verify-image-tree`，helper 只遍历
  `images/train` 和 `images/val`，不遍历或哈希 `images/test`；
- `run_round2.sh` 调用 `verify-base-model-inventory`，helper 实现
  `verify_base_model_inventory()`，允许 manifest 声明的非阻断分发元数据，同时拒绝未被身份策略覆盖的文件；
- 脚本仍包含 dev 的 `--expected-samples 682` 完整覆盖检查。

生产门禁没有缺失；两个测试仍绑定旧实现位置和旧函数名，属于测试过期。

## 处置

只修改测试观察位置：

- 同时验证 `run_round2.sh` 的 CLI 调用入口和 `control_utils.py` 的实际实现；
- 保留“不读取 test 图像”“dev 必须为 682 条”“未知基础模型文件必须失败”的原契约；
- 不修改训练、评测、资源验证或身份验证运行逻辑。

由于 `test_round2.py` 是受控包锁定的 Git 对象，同时更新：

- `immutable-manifest.json` 中的 `test_round2.py` Git blob；
- `SHA256SUMS` 中的 `immutable-manifest.json` SHA256。

## 验证

- 两个原始失败测试：`2 passed`
- `modules/change_captioning/tests`：`45 passed`
- 全仓：`382 passed, 22 warnings`
- `control_utils.py verify-checksums SHA256SUMS`：7/7 文件 `OK`
- 临时调试日志：未添加

第一次模块复跑的 45 个测试断言已全部通过，但 pytest 清理 Windows 临时目录符号链接时触发
`PermissionError`；使用全新显式 `--basetemp` 后以退出码 0 得到 `45 passed`。该清理异常与
测试项根因无关。
