# StarVision 后端

本目录实现 StarVision 的 Web 控制面与单 GPU 执行面。前端只通过版本化 HTTP API 和 SSE 访问系统；FastAPI 进程不导入真实模型、不初始化 CUDA。真实模块只在独立 Worker 中延迟构造，并通过现有 `StarVisionAgent` 编排。

## 已实现范围

- 九模块固定能力目录与显式异步执行接口。
- HttpOnly Cookie Session，以及面向本地开发的 `X-Session-ID` 兼容入口。
- Conversation、Message、受控图像上传、JPEG 预览、Artifact 下载与 Session 所有权校验。
- 任务快照、任务历史与会话消息中的资产引用返回服务端持久化的 `original_filename`；请求 DTO
  仍只接受 `asset_id + role`，不信任客户端自报文件名。
- SQLite WAL 持久化任务、步骤、Attempt、事件、Worker 心跳和 lease。
- 有界队列、幂等提交、取消、全量重试、失败步骤复用和过期 lease 恢复。
- 支持 `Last-Event-ID` 的 SSE 事件回放。
- `TaskExecutor`、Fake Executor 与真实 `StarVisionAgentExecutor`。
- PNG/Base64 产物外置、路径脱敏和稳定错误码。
- 语义分割提供原始掩膜、彩色预览和原图叠加 Artifact；目标计数和视觉定位提供带框原图
  Artifact。前端必须读取 `artifacts[].download_url` 并直接显示模块生成的图像，不得依赖
  Worker 内部 Base64 字段，也不得在 UI 中根据坐标或掩膜二次绘制结果图。
- 灾害评估将受影响 mask、建筑损伤 mask 和证据 overlay 外置为三类受 Session 保护的
  Artifact；双时相输入角色、报告、质量警告与模型身份保留在标准 `ModuleResult` 中。
- 自然语言自动路由支持 `response_language=auto|zh|en`；文本型模块会校验实际输出语言，必要时
  复用基础 MLLM 做不改变事实的翻译，而不是只修改 `language` 元数据。
- 目标计数支持可选 `attribute_filters.color` 和归一化 `region_bbox`；结果包含
  `inference_strategy`、`processed_tiles`、区域回显及颜色过滤摘要。超大影像由 Worker 分块，
  API 仍只负责参数校验和异步任务控制。
- 版本化 OpenAPI 与受测试保护的仓库快照。

九模块的前端请求映射与结果展示边界见
[`docs/api-request-mapping.md`](../docs/api-request-mapping.md)。

Fake Worker 的结果都带有 `"mock": true`。Fake 心跳不会让 `/api/v1/health/ready` 返回 200，也不能作为真实模型验收证据。

React + TypeScript 前端已消费本合同。前端能力、认证和九模块联调边界见
[`frontend/README.md`](../frontend/README.md) 与
[`frontend/联调指南.md`](../frontend/联调指南.md)。灾害模块的代码与 Fake 闭环不替代真实
head/LoRA、R0 数据许可和浏览器到 Real Worker 的验收。

## 安装

以下命令均从仓库根目录（下称 `<STARVISION_ROOT>`）执行。每位队员可以自行选择
Conda、venv 或其他 Python 3.11 环境；先激活自己的环境，再统一通过当前环境中的
`python` 调用模块。共享文档和脚本不得绑定某位队员的解释器绝对路径。

```bash
python -m pip install -r requirements.txt
python -m pip install -r backend/requirements.txt
python -m pip check
```

## 启动

Windows 完整系统可在仓库根目录双击 `启动StarVision真实模型.cmd`。启动器会启动 API、Real
Worker 和前端，并按显式 `-PythonExe`、项目 `.venv`、本机 `STARVISION_PYTHON`、PATH 中的
`python` 选择解释器。首次使用先运行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/launch-starvision-real.ps1 -ValidateOnly
```

共享文档不得写入个人解释器路径；需要固定本机环境时使用未提交的 `STARVISION_PYTHON`。

也可以分别启动各进程：

API：

```powershell
$env:STARVISION_BACKEND_DATA_ROOT = 'backend/runtime-data'
$env:STARVISION_BACKEND_ALLOWED_ORIGINS = 'http://127.0.0.1:5173'
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

POSIX Shell 使用 `export STARVISION_BACKEND_DATA_ROOT=backend/runtime-data` 和
`export STARVISION_BACKEND_ALLOWED_ORIGINS=http://127.0.0.1:5173` 设置相同变量。
若接受默认的 `backend/runtime-data/`，可以不设置数据根变量。

真实 Worker（默认模式）：

```powershell
$env:STARVISION_CODE_IDENTITY = '<git-commit>'
python -m backend.worker.main --mode real
```

无 GPU 前端联调 Worker：

```bash
python -m backend.worker.main --mode fake
```

API 与 Worker 必须使用相同的 `STARVISION_BACKEND_DATA_ROOT`。默认运行数据位于被 Git 忽略的 `backend/runtime-data/`。

## 接口与运行状态

- Swagger UI：`http://127.0.0.1:8000/docs`
- OpenAPI：`http://127.0.0.1:8000/api/v1/openapi.json`
- 固定快照：`backend/openapi-v1.json`
- 存活：`GET /api/v1/health/live`
- 就绪：`GET /api/v1/health/ready`
- 脱敏运行摘要：`GET /api/v1/runtime`

真实 Worker 启动前会完成九模块类注册及主要部署文件存在性检查。灾害 head 或 LoRA 未交付时，
包含灾害模块的发布配置会明确预检失败。`ready=200` 仍不代表任一模块已经完成本次真实输入推理、
精度或显存验收；这些结论必须引用当前真实验收证据。

## 配置

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `STARVISION_BACKEND_DATA_ROOT` | `backend/runtime-data` | 数据库与受控文件根目录 |
| `STARVISION_BACKEND_MAX_UPLOAD_BYTES` | `52428800` | 单文件上限 |
| `STARVISION_BACKEND_MAX_IMAGE_PIXELS` | `67108864` | 解码像素上限 |
| `STARVISION_BACKEND_MAX_PENDING_TASKS` | `64` | 非终态队列上限 |
| `STARVISION_BACKEND_MAX_PENDING_TASKS_PER_SESSION` | `4` | 单 Session 非终态任务上限 |
| `STARVISION_BACKEND_MAX_SUBMISSIONS_PER_MINUTE` | `30` | 单 Session 每分钟新任务上限 |
| `STARVISION_BACKEND_MIN_FREE_STORAGE_BYTES` | `536870912` | 就绪所需最小磁盘余量 |
| `STARVISION_BACKEND_WORKER_FRESHNESS_SECONDS` | `15` | Worker 心跳有效期 |
| `STARVISION_BACKEND_TASK_TIMEOUT_SECONDS` | `900` | 在安全边界生效的任务软超时 |
| `STARVISION_BACKEND_SESSION_HOURS` | `24` | Session 有效期 |
| `STARVISION_BACKEND_COOKIE_SECURE` | `false` | HTTPS 部署时设为 `true` |
| `STARVISION_BACKEND_ALLOW_DEVELOPMENT_SESSION_HEADER` | `false` | 仅本机调试时允许 `X-Session-ID` |
| `STARVISION_BACKEND_ALLOWED_ORIGINS` | 空 | 允许写请求的逗号分隔 Origin |
| `STARVISION_BACKEND_ALLOWED_HOSTS` | `127.0.0.1,localhost` | 反向代理或 API 的精确 Host 白名单 |
| `STARVISION_WORKER_MODE` | `real` | `real` 或 `fake` |
| `STARVISION_CODE_IDENTITY` | `unknown` | 当前 Git commit 或构建身份 |

## OpenAPI 快照

接口模型评审后显式重新生成：

```bash
python -m backend.scripts.export_openapi
```

CI 中的快照测试会阻止未同步的接口漂移。

## 测试

```bash
python -m pytest backend/tests -q --import-mode=importlib --basetemp .tmp/backend-test-temp
```

生产部署、恢复顺序与故障边界见 [部署与恢复手册](docs/deployment-and-recovery.md)。
