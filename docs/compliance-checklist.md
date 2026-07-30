# 合规检查清单 — 模块提交前自检

> **版本**: v2.2
> **适用范围**: 所有队员提交 PR 前必须逐项确认

---

## 提交前自检清单

模块开发者提交代码前，逐项确认：

```
□ 1.  模块继承 BaseModule
□ 2.  module_name 全小写下划线分隔
□ 3.  input_schema 定义了 type, required 和 properties
□ 4.  output_schema 包含 status, module, module_version, inference_time_ms
□ 5.  所有抽象方法已实现（_load_model, preprocess, infer, postprocess）
□ 6.  类型注解完整
□ 7.  日志使用 logger 而非 print
□ 8.  路径使用 pathlib 而非字符串拼接
□ 9.  单元测试通过：pytest modules/<module>/tests/ -v
□ 10. Schema合规验证通过
□ 11. 模块可正常实例化：from modules.<module>.src.module import XXXModule
□ 12. __call__ 返回正确格式的字典
□ 13. 开发期模型权重、数据集、缓存和训练输出未提交 Git；最终权重由队长统一发布
□ 14. 代码无 print 调试语句残留
□ 15. README.md 已更新（模块功能、依赖、使用示例）
□ 16. 未覆写 BaseModule.__call__
□ 17. 类名与 modules/__init__.py 的 MODULE_SPECS 完全一致
□ 18. 未向输入注入 _xxx_result 或其他 Schema 外字段
□ 19. 模块未导入 orchestrator，也未直接调用其他任务模块
□ 20. 配置来自全局/模块 YAML、环境变量或 CLI，无本机路径硬编码
□ 21. scripts/train.py 和 scripts/evaluate.py 提供 main(argv=None) -> int
□ 22. 训练和评测脚本支持 --dry-run
□ 23. 统一入口 dry-run 通过
□ 24. python scripts/run.py --list-tools 可发现本模块
□ 25. 全局契约测试通过：pytest orchestrator/tests tests -q --import-mode=importlib
□ 26. LoRA 模块通过 get_shared_mllm_handle() 获取模型，未重复加载基座
□ 27. scripts/accept_module.py --module <module> 验收通过
□ 28. 显式 mock smoke 验收通过：accept_module.py --module <module> --smoke --mock --input '{...}'
□ 29. mock 输出确定且符合 Schema；生产模式缺权重时明确失败，不静默回退
□ 30. MLLM-LoRA 模块已覆盖真实推理路径 fake-real 测试：generate() 不接收 prompt 等辅助字段，processor 输出 tensor 会搬到模型设备
□ 31. MLLM-LoRA 模块训练完成前，不以 --smoke --mock 作为真实模型推理路径的唯一验收依据
□ 32. 训练产物交付后，队长使用 accept_module.py --module <module> --real --input-file <sample.json> 执行真实权重/adapter 验收并保存报告
□ 33. 蒸馏模块必须交付 teacher 使用记录：teacher checkpoint 来源、导出命令、teacher logits/soft masks/pseudo labels 清单、蒸馏训练命令和 baseline 对比指标
□ 34. teacher 权重、teacher logits、soft masks、pseudo labels、训练输出和中间 checkpoint 未提交普通 Git
□ 35. 第一轮训练未达标模块已进入“重训/调参/代码修复”闭环，并在训练结果文档中记录下一步动作
□ 36. 使用受控第二轮执行包的模块，训练机仅通过 docs/training-execution/<module>-round2/run_round2.sh 执行，未绕过 preflight 或人工门禁
□ 37. 受控训练的阶段日志、配置/数据/产物 SHA、资源采样和失败证据已完整回传，未将 dry-run、init-only 或 smoke 写作正式指标
□ 38. 最终候选有人工审批记录，包含选择规则、候选身份、SHA256 和 fallback/未选候选处置
□ 39. 配置路径、模块默认文件名和实际部署文件一致，并全部使用仓库相对路径
□ 40. 最终候选完成不覆盖权重路径的 accept_module.py --real 验收
□ 41. 训练机完整 val、本机固定样本部署测评和最终比赛指标分栏记录，未互相冒充
□ 42. 第一轮、未选候选和失败证据已归档；临时缓存、预测 mask 和本机绝对路径未进入共享配置
```

---

## 违规处理

### 接口契约违规（等级1）

以下情况 **代码不会被合并**，必须修复后重新提交：

- 未继承 BaseModule
- 缺少抽象方法实现
- 输入/输出不符合 JSON Schema
- module_name 命名不规范
- 覆写 BaseModule.__call__
- 类名与动态注册表不一致
- 向输入注入 Schema 外依赖结果
- 绕过统一配置或训练/评测入口
- 修改了其他队员负责的目录
- 训练产物交付后拒绝或遗漏真实权重/adapter `--real` 验收
- 蒸馏模块只提交监督 baseline，却没有 teacher 使用记录和蒸馏对比
- 第一轮训练指标未达标但未给出重训、调参或代码修复闭环计划

### 编码规范违规（等级2）

以下情况 **在 Code Review 中标记**，建议修复：

- 缺少类型注解
- 使用 print 而非 logger
- 字符串路径拼接
- 缺少 docstring

### 文档修改

修改约束文档需满足：
1. 至少 2 名队员同意
2. 在修改 PR 中 @ 所有队员
3. 版本号按 SemVer 递增

---

> **相关文档**:
> - [接口规范 (BaseModule)](interface-spec.md)
> - [编码规范](coding-standards.md)
> - [各模块 JSON Schema](schemas/)
