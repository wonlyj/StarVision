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

## 统一工作台行为

- 任务提交后仍停留在 pathname `/`，同一个三栏工作台内展示任务状态和结果，不跳转到
  `/tasks/...` 路由。任务状态只展示后端可验证的粗粒度状态，不推算百分比，也不展示伪进度阶段。
- 左侧提供八模块快捷入口；模块目录加载失败时可以重试。
- 资源舱展示后端返回的真实 modules，以及当前本地待上传证据、当前会话证据和当前任务证据；
  历史任务按需懒加载。后端目前没有全局资产 list 接口，因此资源舱不是跨任务的素材复用库。
- auto 模式根据用户实际上传的 1 或 2 份证据显示通用输入；显式双时相模块明确标记“前时相”和
  “后时相”。semantic_segmentation 的输入预览和语义分割输出并排展示。
- 已成功加载的输入影像和 semantic_segmentation 输出可以点击打开 lightbox，按 Escape 关闭。
- “新建”和“重新分析”只重置前端当前工作状态，不删除后端历史任务。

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

2026-08-15 本地完整门禁结果：前端 16 个测试文件、230 项测试通过；生产构建通过；
后端 67 项测试通过、1 条 warning（Starlette `httpx` 弃用提示）。浏览器验收使用
Fake Worker 验证同页局部渲染、八模块入口、真实任务历史和语义分割输入/后端结果图，不作为真实模型推理证据。

~~~powershell
cd frontend
npm test -- --run
npm run build
cd ..
python -m pytest backend/tests -q --import-mode=importlib --basetemp .tmp/backend-unified-workbench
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

## 目录维护说明

| 路径/文件 | 作用 |
| --- | --- |
| `src/` | React 应用源码；详见 [src/README.md](./src/README.md)。 |
| `public/` | Vite 原样发布的静态文件；详见 [public/README.md](./public/README.md)。 |
| `package.json` / `package-lock.json` | 前端脚本、依赖声明与锁定版本。 |
| `index.html` | Vite 的 HTML 入口与 React 挂载容器。 |
| `vite.config.ts` | Vite 开发服务器、代理和测试配置。 |
| `tsconfig.json` / `tsconfig.node.json` | 浏览器源码与 Node 配置文件的 TypeScript 编译选项。 |
| `.env.example` | 可提交的环境变量示例；复制为 `.env.local` 后在本机填写。 |
| `.gitignore` | 忽略依赖、构建产物、编译缓存和本机环境变量。 |
| `联调指南.md` | 八模块 API、Worker、Fake/Real 边界和联调流程。 |
| `待完成接口与联调事项.md` | 尚未覆盖的接口能力及后续联调事项。 |

`node_modules/`、`dist/`、`.pytest_cache/`、`*.tsbuildinfo`、编译生成的
`vite.config.js` / `vite.config.d.ts` 和 `.env.local` 都是依赖安装、构建、测试或本机配置内容，
不作为源码维护，也不纳入目录逐文件说明。
