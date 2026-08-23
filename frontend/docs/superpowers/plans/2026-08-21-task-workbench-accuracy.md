# Task Workbench Evidence and Timeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Restore original input filenames after refresh, make completed evidence cards read-only, and replace the running card with a live execution timeline.

**Architecture:** The task artboard builds named display slots from snapshot assets and selects a read-only display mode only for terminal tasks. EvidencePreview owns the no-actions/no-overlay rendering rule. TaskArtboard maps existing state and stage values to the approved timeline; it recalculates on each snapshot or SSE update and never invents numeric progress.

**Tech Stack:** React 18, TypeScript, Vitest, Testing Library, existing controlled image-source hooks and CSS.

---

## Scope after main b72bd1c

PR #51 now provides the change-detection yes/no answer in the backend summary. This frontend plan deliberately does not parse, infer, format, or add a separate has_change field. The pre-existing central ResultWorkbench summary remains the source of that answer. The right-side change-mask overlay remains in scope because it is a presentation defect independent of the answer text.

## File structure

- Modify frontend/src/lib/api.ts: allow restored snapshot/message asset references to carry optional original_filename.
- Modify frontend/src/components/TaskArtboard.tsx: construct named slots, choose terminal read-only evidence, and calculate dynamic timeline nodes.
- Modify frontend/src/components/HomeArtboard.tsx: render original filenames in the active-task hero instead of asset IDs.
- Modify frontend/src/App.tsx: retain restored evidence filenames when task/history assets are converted into resource-bay evidence.
- Modify frontend/src/components/EvidencePreview.tsx: hide edit actions and source-image change-mask overlays in read-only mode.
- Modify frontend/src/App.css: timeline, node-state and read-only evidence styles.
- Modify existing matching Vitest files only. No backend files.

### Task 1: Restore filenames and make completed evidence read-only

**Files:**

- Modify: frontend/src/lib/api.ts:12-15
- Modify: frontend/src/components/TaskArtboard.tsx:33-76,156-186
- Modify: frontend/src/components/EvidencePreview.tsx:71-233
- Test: frontend/src/components/TaskArtboard.test.tsx
- Test: frontend/src/components/HomeArtboard.test.tsx
- Test: frontend/src/App.test.tsx
- Test: frontend/src/components/EvidencePreview.test.tsx

- [ ] **Step 1: Write failing evidence and restoration tests**

~~~tsx
it('hides changing actions and mask overlays in read-only evidence mode', () => {
  const { container } = render(<EvidencePreview
    displayMode="explicit-temporal" slots={[file('before.tif'), file('after.tif')]}
    presentation={{ module: 'change_detection', maskUrl: '/api/v1/artifacts/mask/content' }}
    readOnly onSelectSlot={vi.fn()}
  />);
  expect(screen.queryByRole('button', { name: '更换' })).toBeNull();
  expect(container.querySelector('.evidence-mask')).toBeNull();
  expect(container.querySelector('.evidence-layer-label')).toBeNull();
});

it('uses snapshot names for a restored completed task', () => {
  render(<TaskEvidenceContent snapshot={snapshot({ state: 'completed', assets: [
    { asset_id: 'asset-before', role: 'image_t1', original_filename: 'before.tif' },
    { asset_id: 'asset-after', role: 'image_t2', original_filename: 'after.tif' },
  ] })} onCancel={vi.fn()} feedback={null} />);
  expect(screen.getByText('before.tif')).toBeTruthy();
  expect(screen.getByText('after.tif')).toBeTruthy();
});
~~~

- [ ] **Step 2: Run focused tests and verify they fail**

Run: npm test -- --run src/components/EvidencePreview.test.tsx src/components/TaskArtboard.test.tsx

Expected: FAIL because readOnly is not a prop and reconstructed files use asset IDs.

- [ ] **Step 3: Pass names and terminal state through existing boundaries**

~~~tsx
export interface AssetReference {
  asset_id: string;
  role: 'image' | 'image_t1' | 'image_t2';
  original_filename?: string;
}

const assetFile = (asset: AssetReference | undefined): File | null => asset
  ? new File([], asset.original_filename?.trim() || '未命名影像', { type: 'image/*' })
  : null;

const evidenceReadOnly = Boolean(snapshot && isTerminal(snapshot.state));
<EvidencePreview {...evidence} presentation={presentation} readOnly={evidenceReadOnly} onSelectSlot={() => undefined} />
~~~

Add readOnly?: boolean to EvidencePreviewProps and ImageFrame. When readOnly is true, omit the action container and calculate maskUrl/global layer label only when it is false. In HomeArtboard, format active task assets as role plus original_filename and use 未命名影像 as the missing-field fallback. The existing central ResultWorkbench change-mask preview remains unchanged.

- [ ] **Step 4: Run focused tests and verify they pass**

Run: npm test -- --run src/components/EvidencePreview.test.tsx src/components/TaskArtboard.test.tsx

Expected: PASS.

- [ ] **Step 5: Commit the restored-evidence slice**

~~~powershell
git add frontend/src/lib/api.ts frontend/src/components/TaskArtboard.tsx frontend/src/components/TaskArtboard.test.tsx frontend/src/components/HomeArtboard.tsx frontend/src/components/HomeArtboard.test.tsx frontend/src/components/EvidencePreview.tsx frontend/src/components/EvidencePreview.test.tsx
git commit -m "fix(frontend): preserve task evidence filenames"
~~~

### Task 2: Replace the running card with a live execution timeline

**Files:**

- Modify: frontend/src/components/TaskArtboard.tsx:96-153
- Modify: frontend/src/App.css:149-177
- Test: frontend/src/components/TaskArtboard.test.tsx

- [ ] **Step 1: Write the failing stage-to-timeline test**

~~~tsx
it('marks only real stages complete, current, or waiting', () => {
  render(<TaskMainContent snapshot={snapshot({ state: 'running', stage: 'composing' })} onCancel={vi.fn()} feedback={null} />);
  expect(screen.getByText('接收任务').closest('li')?.getAttribute('data-status')).toBe('complete');
  expect(screen.getByText('执行遥感分析').closest('li')?.getAttribute('data-status')).toBe('complete');
  expect(screen.getByText('整理结果与证据').closest('li')?.getAttribute('data-status')).toBe('current');
  expect(screen.queryByText(/\d+%|预计|00:/)).toBeNull();
});
~~~

- [ ] **Step 2: Run the focused test and verify it fails**

Run: npm test -- --run src/components/TaskArtboard.test.tsx

Expected: FAIL because execution-card has no timeline nodes.

- [ ] **Step 3: Add one mapping and dynamic ordered-list rendering**

~~~tsx
const stageIndex = (snapshot: TaskSnapshot | null): number => {
  const value = snapshot?.stage ?? snapshot?.state;
  if (value === 'composing') return 4;
  if (value === 'running' || value === 'task_started' || value === 'step_running') return 3;
  if (value === 'queued' || value === 'task_queued') return 2;
  if (value === 'validating') return 1;
  return 0;
};
~~~

Render an ol.execution-timeline with five nodes: 接收任务, 校验影像与参数, 等待模型 Worker, 执行遥感分析, 整理结果与证据. The current status label stays taskStatusCopy(snapshot). Unknown nonterminal stages retain the safe raw status label and mark no fabricated phase. Do not render a percentage, ETA, duration, GPU state, or model-internal detail.

- [ ] **Step 4: Add accessible styling and run the focused suite**

Use execution-timeline, data-status='complete', data-status='current', and data-status='waiting' selectors to reproduce the approved vertical progression. Preserve the existing stop-warning and stop button, plus reduced-motion behavior.

Run: npm test -- --run src/components/TaskArtboard.test.tsx

Expected: PASS.

- [ ] **Step 5: Commit the timeline slice**

~~~powershell
git add frontend/src/components/TaskArtboard.tsx frontend/src/components/TaskArtboard.test.tsx frontend/src/App.css
git commit -m "feat(frontend): add live task execution timeline"
~~~

### Task 3: Verify the scoped frontend delivery

**Files:**

- Verify: frontend/src/**
- Verify: frontend/docs/**

- [ ] **Step 1: Run the full frontend test suite**

Run: npm test -- --run

Expected: PASS with every Vitest suite green.

- [ ] **Step 2: Run the production build**

Run: npm run build

Expected: TypeScript build and Vite bundle complete successfully.

- [ ] **Step 3: Confirm scope and patch hygiene**

Run: git status --short; git diff --check

Expected: implementation paths are all under frontend/. Do not stage the pre-existing untracked local-assets/checkmark.png or local-assets/current-step.png unless the implementation deliberately uses and tests them.

- [ ] **Step 4: Hand off the only remaining backend contract**

Tell the backend owner: task snapshot and history assets must include original_filename. The frontend safely falls back to 未命名影像 while this field is absent, but cannot preserve names after refresh without it. No frontend change-detection conclusion field is requested because main b72bd1c already returns that answer through the summary.

## Plan self-review

- Scope coverage: Task 1 covers restored names, read-only cards, removed right-side mask/actions; Task 2 covers the selected dynamic timeline; Task 3 covers verification and backend handoff.
- Placeholder scan: no task depends on an unspecified component, API call, inferred conclusion, or later undefined type.
- Type consistency: AssetReference.original_filename, EvidencePreview.readOnly, and execution-timeline have one spelling throughout the plan.
