# Composite Result Plan Labels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render terminal composite-task result cards in backend plan order and title each card with its original sub-request label.

**Architecture:** Keep result parsing in `TaskArtboard.tsx`, where terminal snapshots already become displayable `ModuleResult` values. Add a small resolved-result wrapper containing the matched plan label. `ResultWorkbench` receives that optional label and uses it as the heading without changing module-specific presentation.

**Tech Stack:** React, TypeScript, Vitest, Testing Library.

---

## File structure

- `frontend/src/components/TaskArtboard.tsx`: validate `result.plan[]`, map `task_id` to `step_id`, order results, and pass labels to cards.
- `frontend/src/components/TaskArtboard.test.tsx`: cover ordering, repeated modules, and legacy fallbacks.
- `frontend/src/components/ResultWorkbench.tsx`: render the optional request label as the heading.
- `frontend/src/components/ResultWorkbench.test.tsx`: verify heading fallback independently.

### Task 1: Plan-driven ordering test

**Files:**
- Modify: `frontend/src/components/TaskArtboard.test.tsx`

- [ ] **Step 1: Write the failing composite-plan test**

```tsx
it('orders repeated module results by plan and labels each card with its sub-request', () => {
  render(<TaskMainContent snapshot={snapshot({
    state: 'completed', requested_module: null,
    result: {
      response: '任务完成',
      plan: [
        { task_id: 'step-ask-roads', label: '道路是否被积水淹没？' },
        { task_id: 'step-ask-cars', label: '画面中有多少辆汽车？' },
      ],
      results: [
        { step_id: 'step-ask-cars', module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '12 辆汽车' }, artifacts: [] },
        { step_id: 'step-ask-roads', module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '道路未被淹没' }, artifacts: [] },
      ],
    },
  })} onCancel={vi.fn()} feedback={null} />);

  expect(screen.getAllByRole('heading', { level: 2 }).map((heading) => heading.textContent)).toEqual([
    '道路是否被积水淹没？',
    '画面中有多少辆汽车？',
  ]);
  expect(screen.getAllByLabelText('模块结果：visual_qa')).toHaveLength(2);
});
```

- [ ] **Step 2: Add the missing-label fallback assertion**

Render an automatic result whose matching plan item has only `task_id`, then assert:

```tsx
expect(screen.getByRole('heading', { level: 2, name: '影像智能分析结果' })).toBeTruthy();
```

- [ ] **Step 3: Run RED**

Run: `npm test -- src/components/TaskArtboard.test.tsx`

Expected: the ordering assertion fails because cards still follow `results[]` and headings use module defaults.

### Task 2: Resolve results by explicit step identity

**Files:**
- Modify: `frontend/src/components/TaskArtboard.tsx`

- [ ] **Step 1: Add validated plan and resolved-result shapes**

```ts
interface ResultPlanItem { taskId: string; label?: string; }
interface ResolvedModuleResult { result: ModuleResult; label?: string; }

function asResultPlanItem(value: unknown): ResultPlanItem | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const plan = value as Record<string, unknown>;
  if (typeof plan.task_id !== 'string' || !plan.task_id.trim()) return null;
  const label = typeof plan.label === 'string' && plan.label.trim() ? plan.label.trim() : undefined;
  return { taskId: plan.task_id, label };
}
```

- [ ] **Step 2: Make `outcomeModuleResults` return resolved results**

Preserve explicit-module selection by returning `[{ result: selected }]`. For automatic tasks read `outcome.plan` and order each valid result by exact `result.step_id === plan.taskId`; track result indexes so no result is emitted twice and do not compare module names:

```ts
const plan = Array.isArray(outcome.plan)
  ? outcome.plan.flatMap((item) => {
      const record = asResultPlanItem(item);
      return record ? [record] : [];
    })
  : [];
if (!plan.length) return candidates.map((result) => ({ result }));

const used = new Set<number>();
const ordered = plan.flatMap(({ taskId, label }) => candidates.flatMap((result, index) => {
  if (used.has(index) || result.step_id !== taskId) return [];
  used.add(index);
  return [{ result, label }];
}));
return [...ordered, ...candidates.flatMap((result, index) => used.has(index) ? [] : [{ result }])];
```

- [ ] **Step 3: Adapt all consumers**

Map `ResolvedModuleResult` values back to `.result` in evidence selection. In `TaskMainContent`, pass `requestLabel={item.label}` and `toResultPresentation(item.result, apiBaseUrl)`. Use `results[0]?.result.module_name` in the execution-information fallback.

- [ ] **Step 4: Run GREEN**

Run: `npm test -- src/components/TaskArtboard.test.tsx`

Expected: all TaskArtboard tests pass, including plan ordering and fallback behavior.

### Task 3: Render the request label

**Files:**
- Modify: `frontend/src/components/ResultWorkbench.tsx`
- Modify: `frontend/src/components/ResultWorkbench.test.tsx`

- [ ] **Step 1: Write the failing component test**

```tsx
it('uses a resolved sub-request label as the result-card heading', () => {
  render(<ResultWorkbench
    presentation={{ module: 'visual_qa', status: 'success', summary: '完成', text: '12 辆' }}
    instruction="复合任务"
    requestLabel="画面中有多少辆汽车？"
  />);
  expect(screen.getByRole('heading', { level: 2, name: '画面中有多少辆汽车？' })).toBeTruthy();
});
```

- [ ] **Step 2: Run RED**

Run: `npm test -- src/components/ResultWorkbench.test.tsx`

Expected: the test fails because `requestLabel` is unsupported.

- [ ] **Step 3: Add the optional prop and fallback**

```tsx
interface ResultWorkbenchProps {
  // existing props
  requestLabel?: string;
}
const heading = requestLabel?.trim() || meta.title;
// ...
<div><small>{originLabel} · {meta.eyebrow}</small><h2>{heading}</h2></div>
```

- [ ] **Step 4: Run GREEN**

Run: `npm test -- src/components/ResultWorkbench.test.tsx`

Expected: all ResultWorkbench tests pass.

### Task 4: Verify and commit locally

**Files:**
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Modify: `frontend/src/components/TaskArtboard.test.tsx`
- Modify: `frontend/src/components/ResultWorkbench.tsx`
- Modify: `frontend/src/components/ResultWorkbench.test.tsx`

- [ ] **Step 1: Check whitespace**

Run: `git diff --check`

Expected: no output.

- [ ] **Step 2: Run full verification**

Run: `npm test; npm run build`

Expected: all tests pass and Vite reports `✓ built`.

- [ ] **Step 3: Commit locally for review**

```bash
git add frontend/src/components/TaskArtboard.tsx frontend/src/components/TaskArtboard.test.tsx frontend/src/components/ResultWorkbench.tsx frontend/src/components/ResultWorkbench.test.tsx
git commit -m "fix(frontend): label composite task results"
```

Expected: one code commit ahead of `origin/codex/frontend`; do not push until the user explicitly authorizes it.

