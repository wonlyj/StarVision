# StarVision 后端

该目录是 StarVision 独立的 Web 后端边界。它遵循“API 控制面与 GPU 执行面分离”的设计，不修改六个任务模块的 JSON Schema，也不在 API 进程中初始化 CUDA。

## 当前已完成（后端基础阶段）

- `backend/domain/`：任务状态、任务快照、事件和稳定领域错误。
- `backend/application/`：任务创建、幂等、排队、查询和取消用例。
- `backend/infrastructure/`：SQLite WAL、任务/事件同事务持久化和会话所有权。
- `backend/api/`：FastAPI 工厂、健康检查、任务创建/查询/取消和 SSE 游标续传。
- `backend/worker/`：不加载模型的确定性 Fake Worker，用于前端联调与 CI。
- `backend/tests/`：通过公共服务和 HTTP 接口验证行为。

当前基础阶段尚未实现文件上传、浏览器 Cookie 会话、Worker 心跳/租约、真实 `StarVisionAgent` Worker、产物文件服务和静态前端托管。API 中的 `X-Session-ID` 是开发期所有权边界，不是最终鉴权方案；提交的 `asset_id` 当前只保存引用，尚未校验资产表。

在 Worker 心跳尚未实现前，`/api/v1/health/ready` 会诚实返回 HTTP 503、`status=not_ready` 和 `worker=not_checked`；这不影响开发期手工调用 API 与 Fake Worker，但不能把它解释为真实推理系统已就绪。

## 安装

只能安装到项目指定环境：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' -m pip install -r backend\requirements.txt
& 'D:\anaconda3\envs\starvision\python.exe' -m pip check
```

## 启动 API

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Swagger UI：`http://127.0.0.1:8000/docs`

运行数据默认写入被 Git 忽略的 `backend/runtime-data/`。可用 `STARVISION_BACKEND_DATA_ROOT` 指向其他受控目录。

## 启动 Fake Worker

另开终端运行：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' -m backend.worker.main
```

Fake Worker 的所有结果都包含 `"mock": true`，不能作为真实模型验收或比赛指标。

## 测试

```powershell
$env:TMP = (Resolve-Path '.tmp').Path
$env:TEMP = $env:TMP
& 'D:\anaconda3\envs\starvision\python.exe' -m pytest backend\tests -q --import-mode=importlib --basetemp .tmp\backend-test-temp
```

## 下一阶段

1. 增加受控资产上传、哈希、预览和产物服务。
2. 增加随机会话令牌、Cookie、Origin/Host 和资源归属校验。
3. 增加 Worker 心跳、租约、队列容量和异常恢复。
4. 补齐 Message、`message_id`、`request_id`、`Location`、有界队列和整任务重试合同。
5. 固化 OpenAPI 快照与 SSE 事件 Schema，供前端生成类型并做契约测试。
6. 为 `StarVisionAgent.process_detailed()` 增加可选观察者和取消令牌。
7. 实现唯一 CUDA Worker，并使用当前权重做阶段性真实联调。
8. 二轮训练完成后通过配置切换最终权重，重新执行真实验收与资源测量。
