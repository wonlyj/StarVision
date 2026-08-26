# StarVision 文档索引

> 当前状态日期：2026-08-26。项目治理以根目录 `CLAUDE.md` 为准；本页用于区分当前结论、
> 历史证据、训练执行包和研究资料，避免把旧计划当成生产状态。

当前生产/验收事实仍对应原有八个模块。第九个 `disaster_assessment` 已完成架构和接口设计，
但尚未实现代码、训练真实权重或接入 Web；相关文档必须标记为“设计合同”，不能与八模块已完成
状态混写。

## 当前状态与交付证据

| 入口 | 用途 |
| --- | --- |
| [`../README.md`](../README.md) | 项目总览、快速开始和当前模块状态 |
| [`../backend/README.md`](../backend/README.md) | 已完成后端的安装、API/Worker 启动、配置与测试 |
| [`../backend/openapi-v1.json`](../backend/openapi-v1.json) | 前端开发使用的版本化 API 契约快照 |
| [`../frontend/README.md`](../frontend/README.md) | 已集成前端的能力、启动、目录与验证入口 |
| [`../frontend/联调指南.md`](../frontend/联调指南.md) | API、Worker、Session、八模块联调和真实 E2E 边界 |
| [`system-integration-acceptance-checklist.md`](system-integration-acceptance-checklist.md) | 前后端集成、真实 Worker 与发布验收清单 |
| [`second-round-evaluation/README.md`](second-round-evaluation/README.md) | 七个本轮模块的候选、审批、样例和默认路径验收 |
| [`training-results/`](training-results/) | 八模块训练结果与第一轮/第二轮口径 |
| [`../系统资源估算与可行性分析.md`](../系统资源估算与可行性分析.md) | 当前权重体积、实测资源和最终打包风险 |
| [`modules/disaster-assessment.md`](modules/disaster-assessment.md) | 第九个灾害评估模块的共享 Qwen 架构、训练与验收设计 |
| [`schemas/disaster-assessment.md`](schemas/disaster-assessment.md) | 灾害评估输入输出及计划 Artifact 的冻结接口合同 |

## 规范与接口

| 入口 | 用途 |
| --- | --- |
| [`interface-spec.md`](interface-spec.md) | `BaseModule` 接口契约 |
| [`api-request-mapping.md`](api-request-mapping.md) | 八个已实现模块及灾害评估设计合同的 Web 请求、语言与结果图像约定 |
| [`runtime-visualization-and-color-filtering.md`](runtime-visualization-and-color-filtering.md) | 分割预览、框选结果图、计数颜色条件与前端消费约定 |
| [`frontend-state-result-dto.md`](frontend-state-result-dto.md) | 当前前端状态、结果、Artifact 与待产品化字段边界 |
| [`coding-standards.md`](coding-standards.md) | 编码、测试、路径和提交规范 |
| [`compliance-checklist.md`](compliance-checklist.md) | 提交与交付前检查 |
| [`git-management.md`](git-management.md) | 分支、权重发布、删除同步和审查规则 |
| [`schemas/`](schemas/) | 八个已实现任务模块及灾害评估设计合同的 JSON Schema |
| [`modules/`](modules/) | 八个现有模块的实现状态与灾害评估模块的详细设计 |

后端已通过 PR #44 合入 `main`，前端已通过 PR #48 合入 `main`。前端只通过后端 REST/SSE
契约访问调度与模块能力；自动化测试和 Fake Worker 浏览器闭环已经完成。浏览器到 Real Worker
的八模块端到端验收、最终资源测量和发布环境验证仍是独立门禁。
灾害评估模块只有在代码、head checkpoint、LoRA、三类 Artifact 和浏览器 Real Worker E2E
全部完成后，才能进入同一发布口径。

## 训练、评测与历史

| 入口 | 状态 |
| --- | --- |
| [`training-guide.md`](training-guide.md) | 通用训练与验收指南 |
| [`training-execution/README.md`](training-execution/README.md) | 六套已完成训练轮次的冻结归档；新训练必须建立新版本包 |
| [`second-round-improvement/`](second-round-improvement/) | 第二轮设计依据；现作为历史方案保留 |
| [`first-round-evaluation/README.md`](first-round-evaluation/README.md) | 第一轮固定样本基线与验收证据 |
| [`archive/training-plans/`](archive/training-plans/) | 已执行或已被新结论替代的历史训练计划 |

## 研究资料

- [`基础MLLM选型与教师模型研究报告.html`](基础MLLM选型与教师模型研究报告.html)
- [`知识蒸馏在系统中的应用.html`](知识蒸馏在系统中的应用.html)

## 证据口径

- `docs/second-round-evaluation/` 的本机固定样本结果回答“权重能否部署”，除变化检测外
  不等同于队长本机官方完整 val。
- 训练机交付的完整 val、筛选和多 seed 结果应与本机部署验收分栏记录。
- 第一轮和未选候选均作为审计证据保留，不作为当前生产默认。
- 配置和共享命令使用仓库相对路径；评测 JSON 中的绝对路径仅作为生成该报告的机器 provenance。
