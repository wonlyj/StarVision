# StarVision 前端

StarVision 是独立的 React + TypeScript 前端，提供新建遥感任务、任务运行和任务结果三个状态。
页面由 DOM/CSS 组件构成；卫星、地球、等高线和图标均为项目内独立素材，不使用整张设计稿贴图。

本 README 只保留开发入口；八模块联调、安全 Header、Worker 和权重说明请阅读
[联调指南](./联调指南.md)，待产品化项请阅读
[待完成接口与联调事项](./待完成接口与联调事项.md)。

## 能力范围

- 八模块任务：change_detection、change_captioning、image_captioning、visual_qa、
  visual_grounding、object_counting、scene_classification、semantic_segmentation。
- 受控资产上传、本地 Object URL 即时预览，上传成功后切换到 API 返回的受控 preview URL。
- auto 仅把自然语言作为 Conversation Message 提交；显式模块依据模块契约提交任务。
- 任务页用快照与 SSE 驱动，支持 Last-Event-ID 续连、最终快照回读和取消。
- 结果页只消费后端 ModuleResult：module_name、status、summary、data、artifacts；
  支持文字、指标、Top-K、框/点标注和安全 artifact 掩膜。

## 本地启动

在仓库根目录启动前端：

~~~powershell
cd frontend
Copy-Item .env.example .env.local
npm install
npm run dev
~~~

默认 Vite 代理将 /api 指向 VITE_API_PROXY_TARGET（默认 http://127.0.0.1:8000）。
浏览器正常通过 HttpOnly Cookie Session 访问后端；不要设置开发 Header。仅在受控本机调试时，
才按 [联调指南](./联调指南.md#session-与开发-header) 临时设置
VITE_DEVELOPMENT_SESSION_ID 和后端开关。

## 后端接口

| 前端操作 | v1 接口 | 说明 |
| --- | --- | --- |
| 会话恢复/创建 | GET /api/v1/sessions/current；POST /api/v1/sessions | 首先恢复，仅 401/404 时创建 |
| 上传影像 | POST /api/v1/assets | 返回受控 preview URL |
| 自动路由任务 | POST /api/v1/conversations/{conversation_id}/messages | 不在浏览器猜测模块 |
| 显式模块任务 | POST /api/v1/modules/{module_name}/executions | 提交前校验模块参数与单/双时相证据 |
| 获取状态/结果 | GET /api/v1/tasks/{task_id} | SSE 结束或终态后仍回读权威快照 |
| 任务事件 | GET /api/v1/tasks/{task_id}/events | 使用 Last-Event-ID 断线续连 |
| 取消任务 | POST /api/v1/tasks/{task_id}/cancel | 终态/取消态不再续连 |

前端不直接调用模型，不展示服务器本机路径或 Base64，也不使用已废弃的 model-test 接口。

## 验证

~~~powershell
cd frontend
npm test -- --run
npm run build
~~~

后端 API、Fake/Real Worker、权重配置、已知实时模型限制与真实 E2E 前置条件均见
[联调指南](./联调指南.md)。

## 目录

~~~text
frontend/
├─ public/local-assets/                 # 用户提供的独立视觉素材
├─ src/components/                      # 页面结构、证据预览、结果工作台
├─ src/lib/                             # REST/SSE/模块任务契约
├─ .env.example                         # 浏览器可见的安全环境变量模板
├─ README.md
├─ 联调指南.md
└─ 待完成接口与联调事项.md
~~~
