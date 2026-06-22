# 合规检查清单 — 模块提交前自检

> **版本**: v1.0  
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
□ 13. 模型权重文件由 Git LFS 管理，不在 Git 历史中
□ 14. 代码无 print 调试语句残留
□ 15. README.md 已更新（模块功能、依赖、使用示例）
```

---

## 违规处理

### 接口契约违规（等级1）

以下情况 **代码不会被合并**，必须修复后重新提交：

- 未继承 BaseModule
- 缺少抽象方法实现
- 输入/输出不符合 JSON Schema
- module_name 命名不规范
- 修改了其他队员负责的目录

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
