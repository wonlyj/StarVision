# PR #48 合并阻断修复设计

日期：2026-08-16
分支：`codex/frontend`
目标：修复 PR #48 审查确认的可复现性、跨 Origin、任务恢复、状态真实性与启动安全问题，同时保持八模块现有交互和后端契约稳定。

## 1. 范围与约束

本轮采用最小风险的合同修复，不重写现有 90 个提交，不进行大规模 `App.tsx` 架构重构。新增提交使用规范化的 type/scope；PR 合并时可由维护者选择 squash merge。

允许修改的后端生产文件仅为：

- `backend/api/app.py`
- `backend/worker/task_worker.py`

允许修改对应后端测试与 OpenAPI 快照。若实施中发现必须修改其他后端生产文件，停止并请求用户审核。

## 2. 依赖可复现性

以 `frontend/package.json` 为源重新生成 `frontend/package-lock.json`，确保根 package 条目包含全部 devDependencies，包括 `@types/node`、`@types/react` 和 `@types/react-dom`。

验收不复用现有 `node_modules`：在干净临时目录只复制 package 文件后执行 `npm ci`，随后运行前端完整测试和生产构建。

## 3. Artifact 与资产 URL

`EvidencePreview` 继续只接受以下受控路径：

- `/api/v1/assets/{id}/preview`
- `/api/v1/artifacts/{id}/content`

相对 URL 先基于配置的 `apiBaseUrl` 解析并验证。当前端和 API 不同 Origin 时返回解析后的 API 绝对 URL；同 Origin 时允许保留相对 URL。用户名、密码、查询参数、片段、非 HTTP(S) 协议和非受信 Origin 继续拒绝。

编辑态和任务态的 `EvidencePreview` 都必须收到同一个 `apiBaseUrl`。定位、计数和语义分割继续只显示后端 Artifact，不恢复浏览器绘框或绘制分割掩膜；变化检测保持独立叠加逻辑。

## 4. 刷新后的活动任务恢复

Session 和 Conversation 恢复完成后，复用会话范围的 `GET /api/v1/tasks?limit=20` 数据，选择 newest-first 列表中第一个非终态任务作为当前任务。设置 `taskIdRef` 与 React `taskId` 后复用现有快照读取、SSE、Last-Event-ID、终态权威回读和竞态隔离流程。

没有活动任务时保持编辑态；终态历史任务不自动抢占首页。恢复失败只影响任务恢复，不覆盖已经建立的 Session，也不伪造成功状态。

## 5. 失败信息与结果真实性

失败、拒绝和中断信息从真实 `TaskSnapshot.result` 读取：

- `result.message`：用户可见的安全错误说明；
- `result.error_code`：可选错误代码，不直接替代说明。

不再读取契约中不存在的顶层 `snapshot.error`。

Fake Worker 的 `ExecutionOutcome.metadata.mock === true` 会保留在 `snapshot.result.mock`。结果区和右侧执行信息按以下规则显示：

- `mock === true`：模拟结果／模拟任务；
- 其他情况：模型结果／后端任务结果。

在没有明确运行元数据时不宣称 `REAL MODEL RESULT` 或“真实任务”。

## 6. 服务连接状态

新增只读前端客户端调用 `GET /api/v1/health/ready`。顶部状态由 App 的真实状态驱动：

- Session 尚未完成：连接中；
- API 或 Session 建立失败：服务不可用；
- API 可访问但 readiness 为 503：Worker 未就绪；
- readiness 为 200：服务已连接。

状态检查在 bootstrap 及已有的有界模块目录刷新边界触发，不增加定时轮询，不制造请求风暴。网络错误与 503 必须区分。

## 7. PowerShell 启动安全

非 Smoke 模式不再构造包含路径的 PowerShell `-Command` 字符串。启动器临时设置所需环境变量，使用 `Start-Process -FilePath ... -ArgumentList ...` 直接启动 Python 与 npm 子进程，并在每次启动后恢复父进程环境。

路径作为 `FilePath` 或环境变量值传递，因此包含单引号的合法仓库路径不会破坏命令语法，也不能注入额外命令。

启动器测试增加以下约束：

- 不存在用于启动服务的 `-Command` 拼接；
- API、Worker、前端均使用直接进程参数；
- `RuntimeDataPath` 含单引号时 `ValidateOnly` 仍成功。

## 8. 后端运行状态一致性

`GET /api/v1/runtime` 的 `modules[].runtime_state` 必须调用与 `/api/v1/modules` 相同的 `_module_runtime_state(module_name, heartbeat, worker_freshness_seconds)`。

测试覆盖 recent real/idle、busy、stale、fake、error 和 stopping 心跳，断言两个接口对同一模块返回一致结果。除此之外不改变 Worker 调度或模型加载行为。

## 9. 小范围质量修复

- 删除 `module-contract.ts` 中重复的 `AssetReference`，复用 API 合同类型。
- 为 `_WorkerExecutionObserver` 的 plan、task、step 参数补齐 `Sequence[TaskPlan]`、`TaskPlan`、`ExecutionStep` 类型。
- 不在本轮拆分整个 `App.tsx`；任务恢复选择逻辑可提取为纯函数以降低新增复杂度。

## 10. 测试策略与发布门禁

所有行为改动先增加会失败的回归测试，再写最小实现。至少执行：

1. Artifact/asset 跨 Origin 和恶意 URL 聚焦测试；
2. App 刷新恢复活动任务、服务状态与 SSE 聚焦测试；
3. TaskArtboard 真实失败快照与 Fake/中性结果文案测试；
4. `/runtime` 与 `/modules` 状态一致性后端测试；
5. 启动器安全与单引号路径测试；
6. 干净临时目录 `npm ci`；
7. 前端全量测试和 `npm run build`；
8. 后端全量测试；
9. `git diff --check` 与工作树清理检查。

本轮不执行真实 CUDA 八模块推理；该硬件验收继续作为 PR 合并前独立门禁。
