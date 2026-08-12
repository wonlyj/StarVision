# StarVision Unified Workbench UI Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep task submission, execution feedback, results, evidence, and history inside one stable StarVision three-column workbench while completing all eight module entries, real resource data, semantic-segmentation comparison, and accessible image zoom.

**Architecture:** `App` becomes the single owner of session, task, SSE, catalog, and history state; it always renders one responsive `HomeArtboard` shell. `TaskArtboard` is reduced to embeddable task-content and execution-info regions. Evidence presentation is extended with an explicit display semantic (`single`, `generic`, `explicit-temporal`) and a dedicated accessible lightbox. Resource Bay reads only existing v1 APIs and lazily resolves historical task snapshots.

**Tech Stack:** React, TypeScript, Vite, Vitest, Testing Library, FastAPI v1 REST/SSE contracts, CSS Grid.

---

## File Map

- Modify `frontend/src/lib/api.ts`: add message-list types and `listMessages`.
- Modify `frontend/src/lib/api.test.ts`: lock the real conversation-message contract.
- Modify `frontend/src/App.tsx`: own a non-routing workbench state, module catalog, current task lifecycle, reset, and historical-task selection.
- Modify `frontend/src/App.test.tsx`: prove pathname stability, shell persistence, SSE states, reset, and historical task loading.
- Modify `frontend/src/components/HomeArtboard.tsx`: render editing/task content within one shell and expose all eight module shortcuts.
- Modify `frontend/src/components/HomeArtboard.test.tsx`: cover editing-to-task transitions and eight module selections.
- Modify `frontend/src/components/TaskArtboard.tsx`: export embeddable task main/evidence regions and truthful coarse-grained status.
- Modify `frontend/src/components/TaskArtboard.test.tsx`: remove fixed-progress expectations and cover embedded status/result behavior.
- Modify `frontend/src/components/DashboardChrome.tsx`: data-driven eight-module sidebar and Resource Bay trigger.
- Modify `frontend/src/components/DashboardChrome.test.tsx`: verify eight entries and resource trigger behavior.
- Create `frontend/src/components/ResourceBay.tsx`: module status, current evidence, and lazy history tabs.
- Create `frontend/src/components/ResourceBay.test.tsx`: resource states, lazy history, failure and empty states.
- Modify `frontend/src/components/EvidencePreview.tsx`: generic 1/2-image behavior, semantic input/output comparison, and lightbox integration.
- Modify `frontend/src/components/EvidencePreview.test.tsx`: dynamic slots and semantic output tests.
- Create `frontend/src/components/ImageLightbox.tsx`: accessible image enlargement dialog.
- Create `frontend/src/components/ImageLightbox.test.tsx`: open/close/focus/error behavior.
- Modify `frontend/src/App.css`: unified shell states, eight-item sidebar scrolling, resource tabs, semantic comparison, and lightbox styling.
- Modify `frontend/README.md`: document unified in-place task behavior and Resource Bay limits.

### Task 1: Complete the Existing History API Client

**Files:**
- Modify: `frontend/src/lib/api.ts`
- Test: `frontend/src/lib/api.test.ts`

- [ ] **Step 1: Write the failing message-list client test**

Add a test that proves the frontend reads task-bearing messages using Cookie authentication and an encoded conversation id:

```ts
it('lists persisted conversation messages for resource history', async () => {
  const fetchMock = vi.fn().mockResolvedValue(response({
    items: [{
      message_id: 'msg-1',
      role: 'assistant',
      content: '任务完成',
      assets: [{ asset_id: 'asset-1', role: 'image' }],
      task_id: 'task-1',
      created_at: '2026-08-12T00:00:00Z',
    }],
    next_cursor: null,
    has_more: false,
  }));
  vi.stubGlobal('fetch', fetchMock);

  const result = await listMessages(config, 'conversation/1', 12);

  expect(fetchMock).toHaveBeenCalledWith(
    '/api/v1/conversations/conversation%2F1/messages?limit=12',
    expect.objectContaining({ credentials: 'include' }),
  );
  expect(result.items[0]?.task_id).toBe('task-1');
});
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
npm --prefix frontend test -- --run src/lib/api.test.ts
```

Expected: FAIL because `listMessages` is not exported.

- [ ] **Step 3: Add exact message DTOs and client method**

Add to `api.ts`:

```ts
export interface ApiMessage {
  message_id: string;
  role: 'user' | 'assistant';
  content: string;
  assets: AssetReference[];
  task_id?: string | null;
  created_at: string;
}

export interface MessageListResponse {
  items: ApiMessage[];
  next_cursor?: string | null;
  has_more?: boolean;
}

export async function listMessages(
  config: ApiConfig,
  conversationId: string,
  limit = 20,
): Promise<MessageListResponse> {
  const path = `/api/v1/conversations/${encodeURIComponent(conversationId)}/messages?limit=${limit}`;
  const response = await fetch(endpoint(config, path), {
    headers: headers(config),
    credentials: 'include',
  });
  return parseResponse<MessageListResponse>(response);
}
```

- [ ] **Step 4: Run API tests and build**

Run:

```powershell
npm --prefix frontend test -- --run src/lib/api.test.ts
npm --prefix frontend run build
```

Expected: both PASS.

- [ ] **Step 5: Commit the client slice**

```powershell
git add frontend/src/lib/api.ts frontend/src/lib/api.test.ts
git commit -m "feat(frontend): add conversation message history client"
```

### Task 2: Keep Task Lifecycle Inside One Workbench Shell

**Files:**
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/components/HomeArtboard.tsx`
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Test: `frontend/src/App.test.tsx`
- Test: `frontend/src/components/HomeArtboard.test.tsx`
- Test: `frontend/src/components/TaskArtboard.test.tsx`

- [ ] **Step 1: Write failing App tests for in-place submission and reset**

Add tests that assert the URL and shell remain stable:

```tsx
it('keeps the home workbench mounted after accepting a task', async () => {
  vi.stubGlobal('fetch', freshBackend('task-inline'));
  const { container } = render(<App />);
  await submitImageCaptionTask(container);

  await screen.findByText('影像智能分析结果');
  expect(window.location.pathname).toBe('/');
  expect(screen.getByLabelText('StarVision 工作台')).toBeTruthy();
  expect(screen.getByRole('button', { name: '新建遥感任务' })).toBeTruthy();
});

it('resets an in-place task without deleting its backend history', async () => {
  vi.stubGlobal('fetch', freshBackend('task-reset'));
  const { container } = render(<App />);
  await submitImageCaptionTask(container);
  await screen.findByText('影像智能分析结果');

  fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));

  expect(screen.getByRole('textbox', { name: '遥感任务描述' })).toBeTruthy();
  expect(window.location.pathname).toBe('/');
});
```

The helper `submitImageCaptionTask` must select `image_captioning`, upload one test `File`, fill the instruction, and click `发送任务`, using existing Testing Library patterns.

- [ ] **Step 2: Run tests and verify RED**

Run:

```powershell
npm --prefix frontend test -- --run src/App.test.tsx src/components/HomeArtboard.test.tsx src/components/TaskArtboard.test.tsx
```

Expected: FAIL because `App` pushes `/tasks/{id}` and replaces `HomeArtboard` with a standalone `TaskArtboard`.

- [ ] **Step 3: Replace route-driven screen selection with workbench state**

In `App.tsx`, remove `taskIdFromPath`, the `popstate` listener, `isTaskPage`, `window.history.pushState`, and the legacy task-only shell. Keep `taskId` as ordinary state and return one shell:

```tsx
const [taskId, setTaskId] = useState<string | null>(null);

const startNewTask = useCallback(() => {
  cancelRequestedRef.current = true;
  setTaskId(null);
  setSnapshot(null);
  setFeedback(null);
}, []);

return (
  <div
    className="page-shell responsive-shell"
    data-home-layout={homeLayout}
    style={{
      '--home-sidebar': `${homeColumns.sidebar}px`,
      '--home-main': `${homeColumns.main}px`,
      '--home-evidence': `${homeColumns.evidence}px`,
      '--home-gap': `${homeColumns.gap}px`,
      '--home-right-inset': `${homeColumns.rightInset}px`,
    } as CSSProperties}
  >
    <HomeArtboard
      onSubmitTask={submitHomeTask}
      taskSnapshot={snapshot}
      taskFeedback={feedback}
      onCancelTask={cancel}
      onNewTask={startNewTask}
      apiBaseUrl={bootstrapConfig.baseUrl}
    />
  </div>
);
```

`submitHomeTask` must only call `setTaskId(accepted.task_id)` and return asset previews; it must not change browser history.

- [ ] **Step 4: Make `TaskArtboard` embeddable**

Export focused regions instead of a full dashboard:

```tsx
export interface TaskContentProps {
  snapshot: TaskSnapshot | null;
  onCancel: () => Promise<void>;
  feedback: string | null;
  apiBaseUrl?: string;
}

export function TaskMainContent(props: TaskContentProps) {
  // render hero, truthful status/result workbench, and follow-up composer only
}

export function TaskEvidenceContent(props: TaskContentProps) {
  // render evidence preview and execution information only
}
```

Delete the `DashboardHeader`, `DashboardSidebar`, outer `<main className="task-dashboard">`, document-title side effect, and fixed `stages` progress timeline from this component.

- [ ] **Step 5: Make `HomeArtboard` render editing or task regions inside one shell**

Extend props:

```ts
interface HomeArtboardProps {
  onSubmitTask: (request: HomeTaskSubmitRequest) => Promise<HomeTaskSubmitResult>;
  taskSnapshot?: TaskSnapshot | null;
  taskFeedback?: string | null;
  onCancelTask?: () => Promise<void>;
  onNewTask?: () => void;
  apiBaseUrl?: string;
}
```

Use `const taskActive = Boolean(taskSnapshot);` and preserve the same header/sidebar/grid. In the middle and right columns select content only:

```tsx
<section className="home-main-column">
  {taskActive
    ? <TaskMainContent snapshot={taskSnapshot!} onCancel={onCancelTask!} feedback={taskFeedback ?? null} apiBaseUrl={apiBaseUrl} />
    : <EditingMainContent /* existing hero, mission, composer state */ />}
</section>

<aside className="evidence-column" aria-label="影像与证据">
  {taskActive
    ? <TaskEvidenceContent snapshot={taskSnapshot!} onCancel={onCancelTask!} feedback={taskFeedback ?? null} apiBaseUrl={apiBaseUrl} />
    : <EditingEvidenceContent /* existing upload preview and evidence card */ />}
</aside>
```

The existing component may keep local editing state; `onNewTask` must call its local `reset()` and the App callback.

- [ ] **Step 6: Replace fixed progress with truthful coarse status**

Create a small pure mapping inside `TaskArtboard.tsx`:

```ts
export function taskStatusCopy(snapshot: TaskSnapshot | null) {
  if (!snapshot) return { title: '正在创建任务', detail: '正在上传影像并提交任务。' };
  if (snapshot.state === 'queued' || snapshot.state === 'accepted') {
    return { title: '任务已提交', detail: '正在等待模型 Worker 处理。' };
  }
  if (snapshot.state === 'running') {
    return snapshot.stage === 'composing'
      ? { title: '正在整理结果', detail: '模型推理已结束，系统正在整理结果与证据。' }
      : { title: '模型正在分析影像', detail: '真实模型推理正在运行，请稍候。' };
  }
  return null;
}
```

Render an indeterminate animated indicator with `role="status"` and `aria-live="polite"`; do not render percentage, elapsed-step claims, or estimated time.

- [ ] **Step 7: Run focused tests and commit**

```powershell
npm --prefix frontend test -- --run src/App.test.tsx src/components/HomeArtboard.test.tsx src/components/TaskArtboard.test.tsx
npm --prefix frontend run build
git add frontend/src/App.tsx frontend/src/App.test.tsx frontend/src/components/HomeArtboard.tsx frontend/src/components/HomeArtboard.test.tsx frontend/src/components/TaskArtboard.tsx frontend/src/components/TaskArtboard.test.tsx
git commit -m "fix(frontend): keep task results in unified workbench"
```

Expected: focused tests and build PASS.

### Task 3: Complete Eight-Module Navigation

**Files:**
- Modify: `frontend/src/components/DashboardChrome.tsx`
- Modify: `frontend/src/components/HomeArtboard.tsx`
- Modify: `frontend/src/lib/home-task.ts`
- Test: `frontend/src/components/DashboardChrome.test.tsx`
- Test: `frontend/src/components/HomeArtboard.test.tsx`
- Test: `frontend/src/lib/home-task.test.ts`

- [ ] **Step 1: Write failing eight-entry navigation tests**

```tsx
it('renders every registered module as a quick entry', () => {
  render(<DashboardSidebar mode="home" selectedModule="change_captioning" onModuleSelect={vi.fn()} />);

  const navigation = screen.getByRole('complementary', { name: '任务导航' });
  expect(within(navigation).getAllByRole('button')).toEqual(expect.arrayContaining([
    expect.objectContaining({ textContent: expect.stringContaining('变化检测') }),
    expect.objectContaining({ textContent: expect.stringContaining('变化描述') }),
    expect.objectContaining({ textContent: expect.stringContaining('影像描述') }),
    expect.objectContaining({ textContent: expect.stringContaining('视觉问答') }),
    expect.objectContaining({ textContent: expect.stringContaining('视觉定位') }),
    expect.objectContaining({ textContent: expect.stringContaining('目标计数') }),
    expect.objectContaining({ textContent: expect.stringContaining('场景分类') }),
    expect.objectContaining({ textContent: expect.stringContaining('语义分割') }),
  ]));
});
```

Also assert clicking “语义分割” changes the module `<select>` to `semantic_segmentation`.

- [ ] **Step 2: Run and verify RED**

```powershell
npm --prefix frontend test -- --run src/components/DashboardChrome.test.tsx src/components/HomeArtboard.test.tsx src/lib/home-task.test.ts
```

Expected: FAIL because the sidebar contains only three static scene entries.

- [ ] **Step 3: Define one shared ordered module-entry list**

In `home-task.ts`, export:

```ts
export const quickModuleEntries: Array<{
  module: ModuleName;
  label: string;
  detail: string;
}> = [
  { module: 'change_detection', label: '变化检测', detail: '提取双时相变化区域' },
  { module: 'change_captioning', label: '变化描述', detail: '描述双时相主要变化' },
  { module: 'image_captioning', label: '影像描述', detail: '生成遥感影像描述' },
  { module: 'visual_qa', label: '视觉问答', detail: '基于影像回答问题' },
  { module: 'visual_grounding', label: '视觉定位', detail: '定位文本指代目标' },
  { module: 'object_counting', label: '目标计数', detail: '检测并统计指定目标' },
  { module: 'scene_classification', label: '场景分类', detail: '识别遥感场景类别' },
  { module: 'semantic_segmentation', label: '语义分割', detail: '生成地物分割结果' },
];
```

- [ ] **Step 4: Drive sidebar selection from module names**

Change `DashboardSidebarProps` to:

```ts
interface DashboardSidebarProps {
  mode: 'home' | 'task';
  onNewTask?: () => void;
  selectedModule?: ModuleName | 'auto';
  onModuleSelect?: (module: ModuleName) => void;
}
```

Map `quickModuleEntries` into buttons and use a deterministic existing icon fallback where a unique local icon does not exist. Do not search for or generate new assets.

- [ ] **Step 5: Wire navigation into the existing form**

Pass `selectedModule` and `applyModule` from `HomeArtboard`:

```tsx
<DashboardSidebar
  mode={taskActive ? 'task' : 'home'}
  onNewTask={handleNewTask}
  selectedModule={selectedModule}
  onModuleSelect={(module) => applyModule(module)}
/>
```

- [ ] **Step 6: Verify and commit**

```powershell
npm --prefix frontend test -- --run src/components/DashboardChrome.test.tsx src/components/HomeArtboard.test.tsx src/lib/home-task.test.ts
npm --prefix frontend run build
git add frontend/src/components/DashboardChrome.tsx frontend/src/components/DashboardChrome.test.tsx frontend/src/components/HomeArtboard.tsx frontend/src/components/HomeArtboard.test.tsx frontend/src/lib/home-task.ts frontend/src/lib/home-task.test.ts
git commit -m "feat(frontend): expose all eight module shortcuts"
```

### Task 4: Replace Static Resource Bay with Live Data and History

**Files:**
- Create: `frontend/src/components/ResourceBay.tsx`
- Create: `frontend/src/components/ResourceBay.test.tsx`
- Modify: `frontend/src/components/DashboardChrome.tsx`
- Modify: `frontend/src/components/DashboardChrome.test.tsx`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/App.test.tsx`
- Modify: `frontend/src/App.css`

- [ ] **Step 1: Write failing Resource Bay component tests**

```tsx
it('shows live modules, current evidence, and lazy history', async () => {
  const loadHistory = vi.fn().mockResolvedValue([{
    taskId: 'task-7',
    title: '港区变化检测',
    state: 'completed',
    updatedAt: '2026-08-12T00:00:00Z',
  }]);
  render(<ResourceBay
    modules={[{ name: 'semantic_segmentation', enabled: true, runtime_state: 'ready' }]}
    evidence={[{ assetId: 'asset-1', role: 'image', previewUrl: '/api/v1/assets/asset-1/preview' }]}
    onLoadHistory={loadHistory}
    onSelectTask={vi.fn()}
  />);

  expect(screen.getByText('semantic_segmentation')).toBeTruthy();
  fireEvent.click(screen.getByRole('tab', { name: '历史任务' }));
  await screen.findByText('港区变化检测');
  expect(loadHistory).toHaveBeenCalledTimes(1);
});
```

Add separate tests for an empty evidence list and rejected history Promise with a visible retry button.

- [ ] **Step 2: Run and verify RED**

```powershell
npm --prefix frontend test -- --run src/components/ResourceBay.test.tsx src/components/DashboardChrome.test.tsx src/App.test.tsx
```

Expected: FAIL because `ResourceBay` does not exist and header uses static statuses.

- [ ] **Step 3: Implement Resource Bay contracts and tabs**

Create these public types:

```ts
export interface ResourceEvidenceItem {
  assetId: string;
  role: AssetReference['role'];
  previewUrl: string;
  filename?: string;
  taskId?: string;
}

export interface ResourceHistoryItem {
  taskId: string;
  title: string;
  state: TaskState;
  updatedAt: string;
}

interface ResourceBayProps {
  modules: ModuleCapability[];
  evidence: ResourceEvidenceItem[];
  onLoadHistory: () => Promise<ResourceHistoryItem[]>;
  onSelectTask: (taskId: string) => void;
}
```

Use native buttons with `role="tab"`, one `role="tabpanel"`, lazy-load history only on its first activation, and expose loading/error/empty states with `role="status"` or `role="alert"`.

- [ ] **Step 4: Make `DashboardHeader` host injected Resource Bay content**

Replace the static array and inline panel with:

```tsx
interface DashboardHeaderProps {
  subtitle: string;
  connectionLabel: string;
  resourceBay?: ReactNode;
}

{resourceOpen ? (
  <section className="resource-status-panel" role="dialog" aria-label="资源舱" aria-modal="false">
    <header className="resource-status-heading">...</header>
    {resourceBay}
  </section>
) : null}
```

Preserve Escape close and focus restoration.

- [ ] **Step 5: Load real modules and derive current evidence in `App`**

After session bootstrap, call `listModules(bootstrapConfig)` and store `items`. Derive evidence from the current task snapshot:

```ts
const currentEvidence = useMemo<ResourceEvidenceItem[]>(() =>
  (snapshot?.assets ?? []).map((asset) => ({
    assetId: asset.asset_id,
    role: asset.role,
    previewUrl: `${bootstrapConfig.baseUrl.replace(/\/$/, '')}/api/v1/assets/${encodeURIComponent(asset.asset_id)}/preview`,
    taskId: snapshot?.task_id,
  })), [snapshot]);
```

Before task creation, also pass local selected files from `HomeArtboard` as presentation-only entries; do not claim they are persisted assets until upload succeeds.

- [ ] **Step 6: Implement lazy history from conversations and messages**

Add an App callback:

```ts
const loadResourceHistory = useCallback(async (): Promise<ResourceHistoryItem[]> => {
  const conversations = await listConversations(bootstrapConfig);
  const messagePages = await Promise.all(
    conversations.items.slice(0, 10).map((conversation) =>
      listMessages(bootstrapConfig, conversation.conversation_id, 20)
        .then((page) => ({ conversation, page })),
    ),
  );
  const taskIds = [...new Set(messagePages.flatMap(({ page }) =>
    page.items.flatMap((message) => message.task_id ? [message.task_id] : []),
  ))].slice(0, 20);
  const snapshots = await Promise.all(taskIds.map((id) => getTask(bootstrapConfig, id)));
  return snapshots.map((item) => ({
    taskId: item.task_id,
    title: item.content,
    state: item.state,
    updatedAt: item.updated_at,
  }));
}, []);
```

`onSelectTask` calls `setTaskId(taskId)` and lets the existing snapshot/SSE effect load it in place.

- [ ] **Step 7: Verify and commit**

```powershell
npm --prefix frontend test -- --run src/components/ResourceBay.test.tsx src/components/DashboardChrome.test.tsx src/App.test.tsx
npm --prefix frontend run build
git add frontend/src/components/ResourceBay.tsx frontend/src/components/ResourceBay.test.tsx frontend/src/components/DashboardChrome.tsx frontend/src/components/DashboardChrome.test.tsx frontend/src/App.tsx frontend/src/App.test.tsx frontend/src/App.css
git commit -m "feat(frontend): connect live resource bay history"
```

### Task 5: Make Automatic Evidence Match Actual Upload Count

**Files:**
- Modify: `frontend/src/components/EvidencePreview.tsx`
- Modify: `frontend/src/components/HomeArtboard.tsx`
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Test: `frontend/src/components/EvidencePreview.test.tsx`
- Test: `frontend/src/components/HomeArtboard.test.tsx`
- Modify: `frontend/src/App.css`

- [ ] **Step 1: Write failing generic-evidence tests**

```tsx
it('shows exactly one generic input for automatic routing with one upload', () => {
  const { container } = render(<EvidencePreview
    displayMode="generic"
    slots={[file('one.png'), null]}
    onSelectSlot={vi.fn()}
  />);
  expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
  expect(screen.getByText('输入影像')).toBeTruthy();
  expect(screen.queryByText(/双时相/)).toBeNull();
});

it('shows two generic inputs only after two uploads exist', () => {
  const { container } = render(<EvidencePreview
    displayMode="generic"
    slots={[file('one.png'), file('two.png')]}
    onSelectSlot={vi.fn()}
  />);
  expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
  expect(screen.getByText('输入影像 1')).toBeTruthy();
  expect(screen.getByText('输入影像 2')).toBeTruthy();
});
```

- [ ] **Step 2: Run and verify RED**

```powershell
npm --prefix frontend test -- --run src/components/EvidencePreview.test.tsx src/components/HomeArtboard.test.tsx
```

Expected: FAIL because auto currently maps to temporal mode and always renders two frames with “双时相输入影像”.

- [ ] **Step 3: Replace display inference with an explicit mode**

Use:

```ts
export type EvidenceDisplayMode = 'single' | 'generic' | 'explicit-temporal';

interface EvidencePreviewProps {
  displayMode: EvidenceDisplayMode;
  slots: EvidenceSlots;
  // existing props remain
}
```

Construct frames as follows:

```ts
const populatedCount = slots.filter(Boolean).length;
const visibleSlots = displayMode === 'explicit-temporal'
  ? [[slots[0], '前时相', 0], [slots[1], '后时相', 1]] as const
  : displayMode === 'generic' && populatedCount > 1
    ? [[slots[0], '输入影像 1', 0], [slots[1], '输入影像 2', 1]] as const
    : [[slots[0], '输入影像', 0]] as const;
```

Header title is always “输入影像” for `generic`, “双时相输入影像” only for `explicit-temporal`, and “输入影像” for `single`.

- [ ] **Step 4: Pass the correct mode from editing and task states**

In `HomeArtboard`, auto uses `displayMode="generic"`; explicit temporal forms use `explicit-temporal`; other forms use `single`.

In `TaskArtboard`, use `snapshot.requested_module === null` to select `generic`; otherwise derive explicit temporal from the presence of `image_t1/image_t2`.

- [ ] **Step 5: Verify and commit**

```powershell
npm --prefix frontend test -- --run src/components/EvidencePreview.test.tsx src/components/HomeArtboard.test.tsx src/components/TaskArtboard.test.tsx
npm --prefix frontend run build
git add frontend/src/components/EvidencePreview.tsx frontend/src/components/EvidencePreview.test.tsx frontend/src/components/HomeArtboard.tsx frontend/src/components/HomeArtboard.test.tsx frontend/src/components/TaskArtboard.tsx frontend/src/components/TaskArtboard.test.tsx frontend/src/App.css
git commit -m "fix(frontend): match automatic evidence to uploads"
```

### Task 6: Show Semantic Segmentation Input and Output Side by Side

**Files:**
- Modify: `frontend/src/components/EvidencePreview.tsx`
- Modify: `frontend/src/components/EvidencePreview.test.tsx`
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Modify: `frontend/src/components/TaskArtboard.test.tsx`
- Modify: `frontend/src/App.css`

- [ ] **Step 1: Write a failing semantic comparison test**

```tsx
it('renders semantic segmentation as separate input and output frames', () => {
  const { container } = render(<EvidencePreview
    displayMode="single"
    slots={[file('scene.png'), null]}
    assetPreviews={['/api/v1/assets/scene/preview', null]}
    presentation={{
      module: 'semantic_segmentation',
      maskUrl: '/api/v1/artifacts/segment/content',
    }}
    onSelectSlot={vi.fn()}
  />);

  expect(screen.getByRole('img', { name: '输入影像' }).getAttribute('src'))
    .toBe('/api/v1/assets/scene/preview');
  expect(screen.getByRole('img', { name: '语义分割结果' }).getAttribute('src'))
    .toBe('/api/v1/artifacts/segment/content');
  expect(container.querySelector('.evidence-source-frame .evidence-mask')).toBeNull();
});
```

- [ ] **Step 2: Run and verify RED**

```powershell
npm --prefix frontend test -- --run src/components/EvidencePreview.test.tsx src/components/TaskArtboard.test.tsx
```

Expected: FAIL because semantic mask is currently overlaid on the input frame.

- [ ] **Step 3: Add a dedicated artifact frame**

Render semantic segmentation with two peer frames:

```tsx
const semanticOutput = presentation?.module === 'semantic_segmentation' ? maskUrl : undefined;

<div className={`evidence-preview-images ${semanticOutput ? 'evidence-preview-images--comparison' : ''}`}>
  {sourceFrames}
  {semanticOutput ? (
    <figure className="evidence-image-frame evidence-result-frame">
      <button
        type="button"
        className="evidence-image-zoom-trigger"
        aria-label="放大语义分割结果"
        onClick={() => openLightbox({ src: semanticOutput, title: '语义分割结果' })}
      >
        <img className="evidence-result-image" src={semanticOutput} alt="语义分割结果" />
      </button>
      <figcaption><b>语义分割结果</b><span>模型输出</span></figcaption>
    </figure>
  ) : null}
</div>
```

For semantic segmentation, do not pass `maskUrl` into the source `ImageFrame`. Other modules retain their current overlay behavior.

- [ ] **Step 4: Style equal-size comparison frames**

In `App.css`, make `.evidence-preview-images--comparison` a two-column grid at desktop widths and one column below the existing stacked breakpoint. Both `.evidence-source-frame` and `.evidence-result-frame` must share aspect ratio, border, caption height, and `object-fit: cover`/`contain` rules appropriate to their content.

- [ ] **Step 5: Verify and commit**

```powershell
npm --prefix frontend test -- --run src/components/EvidencePreview.test.tsx src/components/TaskArtboard.test.tsx
npm --prefix frontend run build
git add frontend/src/components/EvidencePreview.tsx frontend/src/components/EvidencePreview.test.tsx frontend/src/components/TaskArtboard.tsx frontend/src/components/TaskArtboard.test.tsx frontend/src/App.css
git commit -m "feat(frontend): compare segmentation input and output"
```

### Task 7: Add Accessible Image Enlargement

**Files:**
- Create: `frontend/src/components/ImageLightbox.tsx`
- Create: `frontend/src/components/ImageLightbox.test.tsx`
- Modify: `frontend/src/components/EvidencePreview.tsx`
- Modify: `frontend/src/components/EvidencePreview.test.tsx`
- Modify: `frontend/src/App.css`

- [ ] **Step 1: Write failing lightbox behavior tests**

```tsx
it('opens a modal image and restores focus after Escape', () => {
  const trigger = document.createElement('button');
  trigger.textContent = '输入影像';
  document.body.append(trigger);
  trigger.focus();
  const onClose = vi.fn();

  render(<ImageLightbox src="/api/v1/assets/a/preview" title="输入影像" onClose={onClose} />);
  expect(screen.getByRole('dialog', { name: '输入影像' })).toBeTruthy();
  fireEvent.keyDown(document, { key: 'Escape' });
  expect(onClose).toHaveBeenCalledTimes(1);
});
```

At the integration level, click an input-image zoom trigger, assert the dialog image source, close it, and assert focus returns to the trigger. Add a separate test for artifact-result enlargement.

- [ ] **Step 2: Run and verify RED**

```powershell
npm --prefix frontend test -- --run src/components/ImageLightbox.test.tsx src/components/EvidencePreview.test.tsx
```

Expected: FAIL because no dialog or zoom trigger exists.

- [ ] **Step 3: Implement the focused dialog**

Create:

```tsx
import { useEffect, useRef, useState } from 'react';

interface ImageLightboxProps {
  src: string;
  title: string;
  onClose: () => void;
  restoreFocusTo?: HTMLElement | null;
}

export function ImageLightbox({ src, title, onClose, restoreFocusTo }: ImageLightboxProps) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    closeRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      restoreFocusTo?.focus();
    };
  }, [onClose, restoreFocusTo]);

  return (
    <div className="image-lightbox-backdrop" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <section className="image-lightbox" role="dialog" aria-modal="true" aria-label={title}>
        <header><h2>{title}</h2><button ref={closeRef} type="button" onClick={onClose} aria-label="关闭大图">×</button></header>
        {failed
          ? <p role="alert">影像预览加载失败。</p>
          : <img src={src} alt={title} onError={() => setFailed(true)} />}
      </section>
    </div>
  );
}
```

- [ ] **Step 4: Integrate only successfully previewable controlled images**

In `EvidencePreview`, store:

```ts
const [lightbox, setLightbox] = useState<{ src: string; title: string; trigger: HTMLElement } | null>(null);
```

Wrap loaded source and result images in native buttons. Do not open the dialog for the GeoTIFF fallback or for a URL rejected by `assetPreviewUrl`/`artifactContentUrl`.

- [ ] **Step 5: Add lightbox styling and reduced-motion behavior**

Use a fixed full-screen backdrop, a contained image with `max-width`/`max-height` and `object-fit: contain`, visible focus rings, and a `prefers-reduced-motion: reduce` rule that removes entrance transitions.

- [ ] **Step 6: Verify and commit**

```powershell
npm --prefix frontend test -- --run src/components/ImageLightbox.test.tsx src/components/EvidencePreview.test.tsx
npm --prefix frontend run build
git add frontend/src/components/ImageLightbox.tsx frontend/src/components/ImageLightbox.test.tsx frontend/src/components/EvidencePreview.tsx frontend/src/components/EvidencePreview.test.tsx frontend/src/App.css
git commit -m "feat(frontend): enlarge evidence and result images"
```

### Task 8: Full Regression, Real Browser Flow, and Documentation

**Files:**
- Modify: `frontend/README.md`
- Modify only if a regression demands it: files from Tasks 1-7

- [ ] **Step 1: Update README with the implemented behavior**

Document these exact facts:

```markdown
- 任务提交后保持在同一个三栏工作台，不修改为 `/tasks/{id}` 页面。
- 运行提示只展示后端可验证的排队、推理、整理结果与终态，不显示虚构百分比。
- 资源舱展示八模块实时目录、当前上下文影像和会话历史任务；当前后端没有全局资产列表，因此不提供素材库复用。
- 自动路由依据实际上传数量显示一张或两张输入影像。
- 语义分割默认并排展示输入影像与分割结果，输入/输出影像均可放大。
```

- [ ] **Step 2: Run the complete automated gate**

```powershell
npm --prefix frontend test -- --run
npm --prefix frontend run build
python -m pytest backend/tests -q --import-mode=importlib --basetemp .tmp/backend-unified-workbench
```

Expected: all frontend tests PASS, build PASS, backend tests remain at the repository baseline with no new failures.

- [ ] **Step 3: Start API, real or fake Worker, and frontend**

Use the repository-relative commands documented in `frontend/README.md` and `backend/README.md`. For UI-only verification, Fake Worker is allowed; for final integration evidence, use Real Worker when CUDA and all weights are available.

- [ ] **Step 4: Execute browser acceptance cases**

Verify at the visible UI:

1. Submit one image to `image_captioning`; pathname stays `/`, left sidebar and header do not disappear, middle column shows result, right column shows one input.
2. Auto route with one image and then two images; right column renders exactly one and two frames and never says “双时相输入影像”.
3. Submit `change_captioning`; explicit inputs retain 前时相/后时相 labels.
4. Submit `semantic_segmentation`; input and output appear side by side.
5. Open and close both input and segmentation-result lightboxes with mouse and Escape.
6. Select all eight sidebar entries and confirm the module form changes.
7. Open Resource Bay; confirm module states are live, history loads on demand, and selecting history changes the current workbench without navigation.
8. Click “新建遥感任务” from running and completed states; confirm editing state returns and stale SSE updates do not overwrite it.

- [ ] **Step 5: Check repository cleanliness and commit docs/final fixes**

```powershell
git diff --check
git status --short
git add frontend/README.md
git commit -m "docs(frontend): describe unified workbench behavior"
```

Do not add existing unrelated untracked files. Remove only generated `frontend/dist` and the exact temporary pytest directory created by Step 2 after verifying their resolved paths are inside the repository.

## Completion Criteria

- Submission never replaces the full dashboard or changes the pathname.
- The same header/sidebar/grid persists through editing, running, success, failure, cancellation, reset, and history selection.
- No fixed percentage or fabricated model-internal step is displayed.
- Eight module shortcuts are present and use the existing module contracts.
- Resource Bay contains only API-backed module and history data plus current-context evidence.
- Auto evidence count and labels match one/two actual uploads.
- Semantic segmentation shows separate input and output frames.
- Input and result images open in an accessible, keyboard-closeable lightbox.
- Frontend tests/build and backend regression tests pass.
