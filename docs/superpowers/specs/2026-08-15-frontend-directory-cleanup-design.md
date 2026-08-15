# Frontend Directory Cleanup Design

## Goal

整理 `frontend/` 的源码、静态素材与生成物边界，在不改变现有前端行为和目录结构的前提下，删除能够证明无用的文件，并为每个业务目录提供可维护的文件职责说明。

## Scope

README 覆盖以下业务目录：

- `frontend/`
- `frontend/public/`
- `frontend/public/local-assets/`
- `frontend/src/`
- `frontend/src/components/`
- `frontend/src/lib/`

以下目录或本机内容不纳入逐文件说明：

- `frontend/node_modules/`：包管理器安装的第三方依赖。
- `frontend/dist/`：Vite 生产构建产物。
- `frontend/.pytest_cache/`：测试工具缓存。
- `frontend/.env.local`：不应提交的本机环境变量。
- TypeScript 增量构建缓存和由 `vite.config.ts` 编译生成的 JavaScript/声明文件。

## Cleanup Policy

采用保守清理策略：只有满足以下任一条件的文件才允许删除。

1. 文件由构建或测试工具生成，已有 `.gitignore` 规则，且可由标准命令重新生成。
2. 静态素材在 `frontend/src`、样式、HTML 和现有文档中均无引用，并且其注册项同样未被消费。

本次删除目标限定为：

- `frontend/.pytest_cache/`
- `frontend/tsconfig.node.tsbuildinfo`
- `frontend/tsconfig.tsbuildinfo`
- `frontend/vite.config.js`
- `frontend/vite.config.d.ts`
- `frontend/public/local-assets/evidence.png`
- `frontend/public/local-assets/right-floor.png`
- `frontend/public/local-assets/current-step.png`
- `frontend/public/local-assets/checkmark.png`

删除四个素材时，同步移除 `frontend/src/assets.ts` 中对应的 `evidence`、`rightFloor`、`currentStep` 和 `checkmark` 注册字段。其余源码、测试、配置、文档和本机依赖一律保留。

## Documentation Structure

### `frontend/README.md`

保留现有安装、启动、联调和验证说明，增加当前目录结构索引及顶层文件职责表。明确区分源码、配置、本机文件和生成目录。

### `frontend/public/README.md`

说明 Vite `public` 目录的原样发布语义、资源 URL 规则，以及 `local-assets/` 的来源和维护约束。

### `frontend/public/local-assets/README.md`

逐一列出保留的 PNG 文件、界面用途及消费位置。注明素材来自用户提供文件，不应通过搜索结果替换。

### `frontend/src/README.md`

说明应用入口、根组件、全局样式、素材注册表，以及 `components/` 和 `lib/` 的职责边界。

### `frontend/src/components/README.md`

逐一说明每个组件文件和配套测试文件的职责，包括主工作台、证据预览、结果展示、资源舱和灯箱。

### `frontend/src/lib/README.md`

逐一说明 API 客户端、模块合同、任务状态、结果映射、响应式布局和视口工具及其测试。

## Safety Rules

- 不移动现有文件，不批量重命名，不改变公开组件接口。
- 不删除当前未提交但被入口、配置或构建引用的文件。
- 不修改 `node_modules/` 或 `.env.local`。
- 删除前再次运行全仓库精确引用扫描。
- 只删除已解析为 `frontend/` 内部的明确路径，不使用宽泛通配符执行递归删除。
- 保留用户工作树中与本任务无关的修改和未跟踪文件。

## Verification

实施完成后执行：

1. 精确引用扫描，确认已删除素材名和注册字段没有残留。
2. 文件清单检查，确认六个业务目录均有 `README.md`。
3. `npm test -- --run`，验证完整前端测试集。
4. `npm run build`，验证 TypeScript 与 Vite 生产构建。
5. 构建后确认新产生的 `dist/`、`*.tsbuildinfo` 和 Vite 编译副本仍由忽略规则覆盖，并清除本轮生成物。
6. `git diff --check`，检查补丁格式。

## Acceptance Criteria

- 仅删除本设计列出的生成物与四个零引用素材。
- 应用功能、启动方式和前后端接口不发生变化。
- 六个业务目录均包含准确、无占位符的 `README.md`。
- README 覆盖目录内每个保留文件的职责；成对测试文件可以与被测文件放在同一表格中说明。
- 完整前端测试与生产构建通过。
- 本任务之外的用户文件和工作树修改保持不变。
