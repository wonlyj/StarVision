# Stable Workbench Local Rendering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep the StarVision three-column dashboard visually stable while replacing only the middle work area and right evidence slot with real task state and results.

**Architecture:** `App` remains the data orchestrator for sessions, module catalog, recent tasks, task snapshots, SSE, and evidence URLs. `HomeArtboard` owns one permanent header/sidebar/hero/right-column shell and switches two inner slots between edit and task content. `TaskMainContent` and `TaskEvidenceContent` become bounded fragments rather than replacement columns.

**Tech Stack:** React 18, TypeScript, Vite, Vitest, Testing Library, existing StarVision v1 REST/SSE API, existing CSS and local visual assets.

---

## File map

- `frontend/src/components/ResourceBay.tsx`: map backend runtime states to honest Chinese product copy; accept shared history data and an externally requested tab.
- `frontend/src/components/ResourceBay.test.tsx`: verify runtime-state semantics, history states, retry, and history-tab activation.
- `frontend/src/components/DashboardChrome.tsx`: render exactly three visible shortcut cards in a scroll region and real recent tasks in the sidebar.
- `frontend/src/components/DashboardChrome.test.tsx`: verify eight buttons remain accessible, real history replaces static samples, and “view all” requests the history tab.
- `frontend/src/components/HomeArtboard.tsx`: keep header/sidebar/hero/evidence shell mounted and switch only the middle and right inner slots.
- `frontend/src/components/HomeArtboard.test.tsx`: lock stable shell identity and localized task-state updates.
- `frontend/src/components/TaskArtboard.tsx`: render content-only task progress/result and evidence/execution fragments.
- `frontend/src/components/TaskArtboard.test.tsx`: verify no duplicate hero/aside/static tabs and preserve result/evidence behaviors.
- `frontend/src/App.tsx`: load, cache, refresh, and share recent tasks; coordinate opening Resource Bay history.
- `frontend/src/App.test.tsx`: verify real recent history, refresh behavior, and same-page selection concurrency.
- `frontend/src/App.css`: hide scrollbars while preserving scroll, stabilize the two content slots, and polish running/result cards.

## Task 1: Honest module-state presentation

**Files:**
- Modify: `frontend/src/components/ResourceBay.tsx`
- Modify: `frontend/src/components/ResourceBay.test.tsx`

- [ ] **Step 1: Write failing state-mapping tests**

Add a table-driven test using the real public contract:

```tsx
it.each([
  [{ enabled: true, runtime_state: 'unloaded' }, '按需就绪'],
  [{ enabled: true, runtime_state: 'ready' }, '已加载'],
  [{ enabled: true, runtime_state: 'busy' }, '推理中'],
  [{ enabled: false, runtime_state: 'ready' }, '不可用'],
  [{ enabled: true, runtime_state: 'unexpected' }, '状态未知'],
])('maps backend runtime state to honest product copy', (state, label) => {
  render(<ResourceBay modules={[{ name: 'image_captioning', ...state }]} evidence={[]} history={[]} onRetryHistory={vi.fn()} onSelectTask={vi.fn()} />);
  expect(screen.getByText(label)).toBeTruthy();
});
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```powershell
npm --prefix frontend test -- --run src/components/ResourceBay.test.tsx
```

Expected: FAIL because the component currently exposes `unloaded`, `ready`, and `busy` directly.

- [ ] **Step 3: Add the minimal mapping helper**

Implement and export a deterministic helper:

```ts
export function moduleRuntimePresentation(module: ModuleCapability) {
  if (!module.enabled) return { label: '不可用', tone: 'disabled' as const };
  if (module.runtime_state === 'unloaded') return { label: '按需就绪', tone: 'available' as const };
  if (module.runtime_state === 'ready') return { label: '已加载', tone: 'ready' as const };
  if (module.runtime_state === 'busy') return { label: '推理中', tone: 'busy' as const };
  return { label: '状态未知', tone: 'unknown' as const };
}
```

Use its `label` and tone class in every module row. Do not alter submit gating, which continues to use `enabled` only.

- [ ] **Step 4: Verify GREEN**

Run the Task 1 command again. Expected: all Resource Bay tests pass and no English runtime token is visible.

- [ ] **Step 5: Commit Task 1**

```powershell
git add frontend/src/components/ResourceBay.tsx frontend/src/components/ResourceBay.test.tsx
git commit -m "fix(frontend): explain module runtime states"
```

## Task 2: Shared real recent-task data

**Files:**
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/App.test.tsx`
- Modify: `frontend/src/components/ResourceBay.tsx`
- Modify: `frontend/src/components/ResourceBay.test.tsx`
- Modify: `frontend/src/components/DashboardChrome.tsx`
- Modify: `frontend/src/components/DashboardChrome.test.tsx`

- [ ] **Step 1: Write failing sidebar and App tests**

Cover these behaviors:

```tsx
render(<DashboardSidebar
  recentTasks={[{ taskId: 'task-real', title: '识别港区油罐', state: 'completed', updatedAt: '2026-08-13T08:00:00Z' }]}
  recentTasksStatus="ready"
  onRecentTaskSelect={onSelect}
  onViewAllHistory={onViewAll}
/>);
expect(screen.getByText('识别港区油罐')).toBeTruthy();
expect(screen.queryByText('港区变化检测')).toBeNull();
fireEvent.click(screen.getByRole('button', { name: /识别港区油罐/ }));
expect(onSelect).toHaveBeenCalledWith('task-real');
fireEvent.click(screen.getByRole('button', { name: '查看全部对话' }));
expect(onViewAll).toHaveBeenCalledTimes(1);
```

Also add App tests proving that bootstrap loads real conversations/messages/tasks once, terminal task completion refreshes the list, and a partially failed history read still shows successful tasks.

- [ ] **Step 2: Run focused tests and verify RED**

```powershell
npm --prefix frontend test -- --run src/components/DashboardChrome.test.tsx src/components/ResourceBay.test.tsx src/App.test.tsx
```

Expected: FAIL because the sidebar is hard-coded and Resource Bay owns a separate lazy history cache.

- [ ] **Step 3: Lift history state into App**

Add shared state:

```ts
const [recentTasks, setRecentTasks] = useState<ResourceHistoryItem[]>([]);
const [recentTasksStatus, setRecentTasksStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
const [historyRequest, setHistoryRequest] = useState(0);
```

Refactor the existing `loadResourceHistory` into a versioned `refreshRecentTasks()` that retains the existing limits, `Promise.allSettled` partial degradation, task-ID deduplication, and updated-time sort. Store the result in `recentTasks` and return it for compatibility.

Call it after session/conversation bootstrap, after an accepted submission has been persisted, and after a task reaches a terminal snapshot. Guard all writes with a request generation so stale loads cannot replace newer history.

- [ ] **Step 4: Make Resource Bay presentation-only for history**

Replace internal fetching with props:

```ts
interface ResourceBayProps {
  history: ResourceHistoryItem[];
  historyStatus: 'idle' | 'loading' | 'ready' | 'error';
  requestedTab?: { tab: 'modules' | 'evidence' | 'history'; revision: number };
  onRetryHistory: () => void;
  onSelectTask: (taskId: string) => void;
}
```

When `requestedTab.revision` changes, select the requested tab. Preserve module retry, evidence display, empty state, and retry UI.

- [ ] **Step 5: Render real history in DashboardSidebar**

Add typed props and render at most three tasks. Use a small `formatRecentTime(updatedAt)` helper that returns a stable short Chinese date/time rather than locale-dependent full strings. Loading, empty, and error states must be explicit and must never render demo tasks.

- [ ] **Step 6: Connect “view all history” to the existing resource panel**

Let `DashboardHeader` accept an `openRequest` number and open its non-modal panel when the value increases. Let `HomeArtboard` pass the same history request to `ResourceBay` and Header. The sidebar callback increments the request in `App`, selecting the Resource Bay history tab without adding a route.

- [ ] **Step 7: Verify focused tests**

Run the Task 2 command. Expected: all focused tests pass; no static recent title remains in production source.

- [ ] **Step 8: Commit Task 2**

```powershell
git add frontend/src/App.tsx frontend/src/App.test.tsx frontend/src/components/ResourceBay.tsx frontend/src/components/ResourceBay.test.tsx frontend/src/components/DashboardChrome.tsx frontend/src/components/DashboardChrome.test.tsx
git commit -m "feat(frontend): show real recent tasks"
```

## Task 3: Permanent dashboard shell with two local content slots

**Files:**
- Modify: `frontend/src/components/HomeArtboard.tsx`
- Modify: `frontend/src/components/HomeArtboard.test.tsx`
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Modify: `frontend/src/components/TaskArtboard.test.tsx`

- [ ] **Step 1: Write failing stable-shell tests**

Render edit, creating, running, and completed states. Assert that these elements remain mounted in every state:

```tsx
expect(screen.getByRole('banner')).toBeTruthy();
expect(screen.getByLabelText('任务导航')).toBeTruthy();
expect(screen.getByRole('img', { name: '卫星观测地球' })).toBeTruthy();
expect(screen.getByRole('complementary', { name: '影像与证据' })).toBeTruthy();
expect(screen.getByRole('heading', { name: '影像与证据' })).toBeTruthy();
```

Add assertions that task mode has exactly one hero, no `.task-evidence-column`, and no buttons named “并排对比／叠加视图／结果图层”.

- [ ] **Step 2: Run focused tests and verify RED**

```powershell
npm --prefix frontend test -- --run src/components/HomeArtboard.test.tsx src/components/TaskArtboard.test.tsx
```

Expected: FAIL because task mode currently replaces the full middle and right columns.

- [ ] **Step 3: Make HomeArtboard own the permanent middle shell**

Always render:

```tsx
<section className="home-main-column">
  <section className="hero-card">...</section>
  <div className="home-workspace-slot">
    {taskActive
      ? <TaskMainContent ... />
      : <>{/* current mission panel and composer */}</>}
  </div>
</section>
```

The hero title remains the current selected-task title in edit mode and a neutral “遥感智能任务” title while a task is active; its image, dimensions, and description structure stay mounted.

- [ ] **Step 4: Make HomeArtboard own the permanent right shell**

Always render the existing `<aside className="evidence-column">`, background image, heading, and description. Inside it render one `.evidence-content-slot`:

```tsx
{taskActive && taskSnapshot
  ? <TaskEvidenceContent snapshot={taskSnapshot} apiBaseUrl={apiBaseUrl} ... />
  : <>{/* existing EvidencePreview and evidence-priority card */}</>}
```

If task creation is active but no snapshot exists, keep the edit evidence preview so local uploads remain visible.

- [ ] **Step 5: Convert TaskArtboard exports to fragments**

`TaskMainContent` must stop rendering `.task-main-column` and `.task-hero`. It renders only progress/result/terminal actions inside `.task-main-content`.

`TaskEvidenceContent` must stop rendering an `<aside>`, background, title, and tabs. It renders only:

```tsx
<div className="task-evidence-content">
  <EvidencePreview ... />
  <section className="execution-info">...</section>
</div>
```

Keep all existing snapshot asset reconstruction, semantic comparison, change-mask overlay, controlled URL, annotations, cancellation, and result-selection logic unchanged.

- [ ] **Step 6: Verify GREEN and regression behavior**

Run the Task 3 command. Expected: all tests pass; task state updates only the two slots.

- [ ] **Step 7: Commit Task 3**

```powershell
git add frontend/src/components/HomeArtboard.tsx frontend/src/components/HomeArtboard.test.tsx frontend/src/components/TaskArtboard.tsx frontend/src/components/TaskArtboard.test.tsx
git commit -m "refactor(frontend): keep task rendering in dashboard slots"
```

## Task 4: Scroll behavior and result-area visual polish

**Files:**
- Modify: `frontend/src/App.css`
- Modify: `frontend/src/components/DashboardChrome.test.tsx`
- Modify: `frontend/src/components/HomeArtboard.test.tsx`
- Modify: `frontend/src/components/TaskArtboard.test.tsx`

- [ ] **Step 1: Add failing structural style-hook tests**

Assert the module nav uses a named class instead of inline style and that the two task slots expose scroll-region semantics:

```tsx
expect(screen.getByRole('navigation', { name: '模块快捷入口' }).classList).toContain('scene-entry-scroll');
expect(screen.getByTestId('home-workspace-scroll').getAttribute('tabindex')).toBe('0');
expect(screen.getByTestId('evidence-content-scroll').getAttribute('tabindex')).toBe('0');
```

Add a source-level CSS assertion only for critical rules: `overflow-y: auto`, `overflow-x: hidden`, `scrollbar-width: none`, and the WebKit scrollbar selector.

- [ ] **Step 2: Run focused tests and verify RED**

```powershell
npm --prefix frontend test -- --run src/components/DashboardChrome.test.tsx src/components/HomeArtboard.test.tsx src/components/TaskArtboard.test.tsx
```

Expected: FAIL because the sidebar uses inline scrolling and the content slots are not named keyboard-scroll regions.

- [ ] **Step 3: Implement the three-card hidden-scroll module rail**

Add CSS using existing card dimensions:

```css
.scene-entry-scroll {
  width: 100%;
  max-height: 234px;
  overflow-x: hidden;
  overflow-y: auto;
  overscroll-behavior: contain;
  scrollbar-width: none;
}
.scene-entry-scroll::-webkit-scrollbar { width: 0; height: 0; display: none; }
.scene-entry-scroll .scene-entry { max-width: 100%; }
```

Use `tabIndex={0}` and an accessible label on the nav; do not remove any of the eight buttons.

- [ ] **Step 4: Stabilize and polish the middle slot**

Add `.home-workspace-slot`, `.task-main-content`, and `.result-workbench-list` rules so the area flexes inside the existing 946px column, scrolls vertically, hides its scrollbar, and does not expand the outer grid. Replace the unstyled full-width reanalysis button with the existing cyan outline/button vocabulary.

Use `min-height: 0`, `overflow-y: auto`, readable maximum line widths, and existing teal/blue tokens. Do not add global page transitions.

- [ ] **Step 5: Stabilize the right evidence slot**

Add `.evidence-content-slot` and `.task-evidence-content` rules with `min-height: 0`, vertical scroll, hidden scrollbar, and consistent 16px gaps. The execution card occupies the former evidence-priority region without adding a second outer background.

- [ ] **Step 6: Verify focused tests**

Run the Task 4 command. Expected: all focused tests pass and no horizontal scrollbar hook remains.

- [ ] **Step 7: Commit Task 4**

```powershell
git add frontend/src/App.css frontend/src/components/DashboardChrome.test.tsx frontend/src/components/HomeArtboard.test.tsx frontend/src/components/TaskArtboard.test.tsx
git commit -m "style(frontend): polish stable task workbench"
```

## Task 5: Full regression and browser verification

**Files:**
- Modify only if verification exposes a scoped defect in files already listed above.
- Update: `frontend/README.md` only if the test count changes.

- [ ] **Step 1: Run the focused behavior suite**

```powershell
npm --prefix frontend test -- --run src/components/ResourceBay.test.tsx src/components/DashboardChrome.test.tsx src/components/HomeArtboard.test.tsx src/components/TaskArtboard.test.tsx src/App.test.tsx
```

Expected: all focused tests pass.

- [ ] **Step 2: Run the full frontend suite**

```powershell
npm --prefix frontend test -- --run
```

Expected: all test files pass with no unhandled promise rejection.

- [ ] **Step 3: Run the production build**

```powershell
npm --prefix frontend run build
```

Expected: TypeScript and Vite build pass.

- [ ] **Step 4: Run the backend contract regression suite**

```powershell
python -m pytest backend/tests -q --import-mode=importlib --basetemp .tmp/backend-stable-workbench
```

Expected: the maintained backend v1 suite passes; only already documented environment warnings are acceptable.

- [ ] **Step 5: Verify in a real browser at desktop and compact widths**

Start the existing API/frontend services using repository-relative commands from `frontend/README.md`. Inspect at approximately 1920×1080, 1536×864, and a narrow stacked width. Verify:

- all eight quick modules are reachable by wheel while only three cards are visible;
- no visible vertical or horizontal bar appears in the quick-entry rail;
- recent items are real or show an honest empty/error state;
- submitting a task does not replace the top banner, left column, or right-column heading;
- only middle work area and right evidence slot update;
- no static evidence tabs remain;
- long results scroll inside the middle slot;
- semantic input/result and image lightbox still work.

- [ ] **Step 6: Update verification count if necessary**

If the full suite count changes, update only the exact count line in `frontend/README.md`, then rerun `git diff --check`.

- [ ] **Step 7: Clean generated artifacts and commit final verification fixes**

Remove only generated `frontend/dist` and the exact `.tmp/backend-stable-workbench` directory. Do not touch unrelated untracked user files.

```powershell
git diff --check
git status --short
git add frontend/README.md
git commit -m "docs(frontend): update stable workbench verification"
```

Skip the final commit if the README did not change.
