# StarVision 系统集成与发布验收清单

> 版本：v1.0
> 状态日期：2026-08-17
> 适用范围：前端、后端、调度中心、Real Worker 与八模块完成代码集成后的系统级验收。

本清单不替代 `compliance-checklist.md` 的模块提交检查，也不替代各模块训练和默认路径真实验收。
“自动化通过”“Fake Worker 闭环”“Real Worker 就绪”和“八模块真实 E2E”必须分别记录。

## 1. 代码与合同身份

```text
□ 当前分支、commit 和 STARVISION_CODE_IDENTITY 已记录
□ 工作树干净；本地 main 与 origin/main 同步
□ backend/openapi-v1.json 与运行时 OpenAPI 一致
□ 前端只消费版本化 REST/SSE，不直接导入 Agent 或模块
□ 八模块能力目录版本与前端公开参数映射一致
□ 模型、adapter、checkpoint、配置和审批 SHA256 属于同一受控发布
□ 数据集、权重、缓存、运行数据、.env.local 和密钥未进入普通 Git
```

## 2. 可移植环境与启动

```text
□ Python 3.11 项目环境已激活并通过 python -m pip check
□ 前后端依赖从 requirements/lockfile 可重复安装
□ 共享文档和脚本不存在个人盘符、用户目录或解释器路径
□ scripts/launch-starvision-real.ps1 -ValidateOnly 通过
□ Windows 双击启动按 .venv / STARVISION_PYTHON / PATH 选择正确解释器
□ API、Worker、前端使用明确且不冲突的端口
□ API 与 Worker 使用相同 STARVISION_BACKEND_DATA_ROOT
□ 同一设备只运行一个 Real Worker
```

## 3. 自动化门禁

```text
□ npm ci --ignore-scripts 通过
□ frontend Vitest 全量通过
□ frontend production build 通过
□ backend/tests 全量通过
□ orchestrator/tests 与仓库集成测试通过
□ Python compileall 通过
□ 启动器可移植性测试通过
□ OpenAPI 快照测试通过
□ git diff --check 通过
□ Markdown 相对链接与共享路径扫描通过
```

测试数量只记录在带日期的验收记录中，不作为长期固定合同；新增测试后必须同步当次记录。

## 4. Fake Worker 浏览器闭环

```text
□ Session 恢复/创建、Conversation 和 Asset 上传成功
□ 自动路由与八模块显式入口均能提交任务
□ Task 快照、SSE、Last-Event-ID、终态回读和取消可用
□ 刷新后能恢复当前 Session 最近的非终态任务
□ 模块目录和 readiness 失败时显示真实降级状态并可重试
□ mock === true 显示模拟结果；其他值不冒充真实
□ 视觉定位、计数、分割直接显示后端 Artifact，不在浏览器重绘
□ 开发 Header 不会发送到非 API Origin 或非受控路径
□ Blob URL 在来源切换、卸载和失败时正确中止/释放
```

Fake Worker 通过只证明浏览器—API—任务—SSE—Artifact 软件闭环，不证明模型精度、CUDA、
显存、权重身份或生产就绪。

## 5. Real Worker 就绪

```text
□ 无 Worker 时 live=200、ready=503
□ Fake Worker 不会令生产 readiness 为 200
□ Real Worker 心跳新鲜且 runtime_mode=real
□ 八模块类注册和主要部署文件检查通过
□ verification.artifact_paths_verified=true
□ 缺失权重、adapter、CUDA 或配置时明确失败，不回退 Fake
□ API 进程未导入模型或初始化 CUDA
```

`ready=200` 只证明控制面、存储、心跳、注册和部署文件检查通过，不等于八模块真实推理通过。

## 6. 八模块浏览器真实 E2E

每个模块分别保存以下字段：

```text
□ 模块名和能力目录版本
□ 受控输入 Asset、角色和 SHA256/来源
□ 用户自然语言、公开参数和输出语言
□ task_id、conversation_id、代码身份和 Worker 模式
□ 最终 TaskSnapshot、ModuleResult 和安全错误字段
□ Artifact ID、kind、media_type、download_url 和可读性
□ 设备、冷/热启动、端到端耗时和峰值显存
□ 模块默认权重/adapter/checkpoint 身份
□ 浏览器截图或等价可审计证据
```

至少覆盖：

- `change_detection`：双时相输入与 `change_mask`；
- `change_captioning`：双时相描述及中英文输出；
- `image_captioning`：单图描述及中英文输出；
- `visual_qa`：中文/英文问题与安全失败；
- `visual_grounding`：指代表达、单框结构和 `grounding_overlay`；
- `object_counting`：中英文目标、区域/颜色条件和 `counting_overlay`；
- `scene_classification`：默认 `top_k=1` 与高级候选；
- `semantic_segmentation`：索引 mask、彩色 preview 和 `segmentation_overlay`。

## 7. 故障与恢复

```text
□ API 重启不伪造任务状态，客户端可从快照恢复
□ Worker 崩溃/lease 过期进入 interrupted 并保留 Attempt/事件
□ retry 创建新任务，不原地复活旧任务
□ cancel_requested 与 cancelled 状态可区分
□ 队列满、存储不足、权重缺失和模块失败返回受控错误
□ 日志、JSON、SSE 和结果不泄露路径、环境变量、堆栈或 Base64 大对象
□ 数据库、WAL/SHM、Asset 和 Artifact 备份/恢复流程经过演练
```

## 8. 生产部署安全

```text
□ 前端使用 production build，由静态服务器/反向代理提供
□ HTTPS 下启用 Secure Cookie
□ Allowed Origins 和 Allowed Hosts 使用精确白名单
□ 反向代理限制请求体并关闭 SSE 响应缓冲
□ 开发 Session Header 在共享、预发布和生产环境关闭
□ Artifact 和 Asset 读取执行 Session 所有权校验
□ 运行数据目录不在 Git 中，并由受限系统账户读写
□ TLS、Cookie、跨 Origin、刷新恢复和 Artifact 下载完成浏览器验证
```

## 9. 最终资源与发布报告

```text
□ 最终发布介质文件清单、大小和 SHA256 已冻结
□ 基座最终量化格式、精度和加载策略已记录
□ 八模块统一口径的冷/热延迟、吞吐和峰值显存已测量
□ 复合任务的调度、卸载、失败传播和峰值资源已测量
□ 前端静态资源、Python/Node 依赖和运行数据增量已分栏统计
□ 官方指标、训练交付完整 val、本机部署测评和系统 E2E 未混报
□ 发布分支/标签、代码身份、配置和回滚点已记录
```

## 10. 验收结论模板

```text
代码身份：
环境与设备：
自动化门禁：PASS / FAIL
Fake 浏览器闭环：PASS / FAIL / NOT RUN
Real Worker readiness：PASS / FAIL / NOT RUN
八模块真实 E2E：PASS / PARTIAL / FAIL / NOT RUN
资源测量：COMPLETE / PARTIAL / NOT RUN
阻断项：
非阻断待办：
证据目录：
审批人及日期：
```

只有自动化、Real Worker、八模块真实 E2E、资源与生产部署门禁均有可追溯证据时，才能声明
系统完成最终生产/比赛发布验收。
