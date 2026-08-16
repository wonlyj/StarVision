# PR #48 第二轮审查修复设计

## 目标

消除第二轮审查的三个 P2，并完成两个可以无风险处理的 P3，使页面状态、结果来源和开发调试认证保持真实且一致。

## 方案

### 运行状态刷新

保留现有无轮询设计。抽取一个有界的运行状态刷新入口，同时请求模块目录与 `/api/v1/health/ready`。在启动、任务接受、首次终态、立即取消终态、模块重试和资源舱打开时调用。两个请求继续使用各自的请求版本号，旧响应不能覆盖新状态。

### 结果来源

只有 `snapshot.result.mock === true` 能确认是模拟结果。`false`、缺失或其他值一律使用中性“模型结果／后端任务结果”。在后端提供受控 `execution_mode` 契约并更新 OpenAPI 前，前端不声明“真实模型结果”。

### 开发 Header 下的图片认证

Cookie 模式继续让 `<img>` 直接读取受控 URL。仅当配置了 `VITE_DEVELOPMENT_SESSION_ID` 时，证据组件使用 `fetch`，同时携带 `credentials: include` 与 `X-Session-ID`，把成功响应转换为 Object URL 后交给图片和灯箱。URL 变化、组件卸载或请求取消时释放 Object URL。失败时显示现有安全回退，不把 Header 写入 URL。

该方案优于“额外建立 Cookie Session”：开发 Header 创建的资产属于显式开发 Session，另建 Cookie Session 会造成资产归属不一致。

### 清理与规范

删除目录清理规格已列明、且源码零引用的 `evidence.png`、`right-floor.png`、`current-step.png`、`checkmark.png` 及其注册字段和旧断言。为 `_WorkerExecutionObserver` 四个公共协议方法补充简短 docstring。历史提交信息不改写，PR 采用 squash merge 时使用符合 `<type>(<scope>): ...` 的最终提交信息。

## 验收

- readiness 在全部既有模块目录刷新边界同步更新，且没有定时轮询风暴。
- `mock:false` 与缺失值均显示中性文案；只有 `mock:true` 显示模拟结果。
- 开发 Header 模式的资产预览、结果图和掩膜通过认证 fetch 加载；正常 Cookie 模式不增加 fetch。
- 四个零引用素材和注册字段从仓库移除；observer docstring 符合规范。
- 前端全量测试、生产构建、后端全量测试、compileall、启动器测试和 `git diff --check` 全部通过。
