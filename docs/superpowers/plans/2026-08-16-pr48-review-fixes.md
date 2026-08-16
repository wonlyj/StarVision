# PR #48 Review Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove every P1/P2 blocker reported on PR #48 while preserving the existing eight-module workbench and limiting backend production edits to the two user-approved files.

**Architecture:** Keep the current React workbench and v1 API client, adding narrowly scoped state and URL helpers instead of restructuring `App.tsx`. Reuse the backend module-runtime helper in `/runtime`, replace launcher command interpolation with direct process arguments, and prove every behavior with a RED/GREEN regression before running clean-install and full-suite gates.

**Tech Stack:** React 19, TypeScript, Vitest, Testing Library, Vite, FastAPI, pytest, PowerShell 5.1+, npm lockfile v3.

---

### Task 1: Restore deterministic frontend installation

**Files:**
- Modify: `frontend/package-lock.json`
- Verify: `frontend/package.json`

- [ ] **Step 1: Reproduce the lock mismatch**

Run:

```powershell
npm --prefix frontend ci --ignore-scripts
```

Expected: FAIL before regeneration with missing `@types/node`, `@types/react`, or `@types/react-dom` lock entries.

- [ ] **Step 2: Regenerate only the lockfile from the declared package contract**

Run:

```powershell
npm --prefix frontend install --package-lock-only --ignore-scripts
```

Expected: `frontend/package-lock.json` changes and its root package contains all `dependencies` and `devDependencies` from `frontend/package.json`.

- [ ] **Step 3: Verify a clean lockfile install independently of the existing node_modules**

Create a temporary directory, copy `package.json` and `package-lock.json`, then run:

```powershell
npm ci --ignore-scripts
```

Expected: PASS from the temporary directory.

- [ ] **Step 4: Commit the reproducibility fix**

```powershell
git add frontend/package-lock.json
git commit -m "fix(frontend): synchronize dependency lockfile"
```

### Task 2: Resolve controlled API images against the backend Origin

**Files:**
- Modify: `frontend/src/components/EvidencePreview.test.tsx`
- Modify: `frontend/src/components/EvidencePreview.tsx`
- Modify: `frontend/src/components/HomeArtboard.test.tsx`
- Modify: `frontend/src/components/HomeArtboard.tsx`

- [ ] **Step 1: Add RED tests for cross-Origin asset and Artifact URLs**

Add tests that render with `apiBaseUrl="http://127.0.0.1:8000"`, a relative asset preview, and a relative Artifact URL, then assert the rendered `src` values are:

```ts
expect(source).toHaveAttribute(
  'src',
  'http://127.0.0.1:8000/api/v1/assets/asset-1/preview',
);
expect(result).toHaveAttribute(
  'src',
  'http://127.0.0.1:8000/api/v1/artifacts/artifact-1/content',
);
```

Also retain assertions that foreign absolute Origins, credentials, queries, fragments, `data:`, and `file:` are rejected.

- [ ] **Step 2: Run the URL tests and observe the expected failure**

```powershell
npm --prefix frontend test -- --run src/components/EvidencePreview.test.tsx
```

Expected: FAIL because the component currently returns the original relative string.

- [ ] **Step 3: Return the canonical trusted URL**

Change the successful branch of `controlledApiUrl` to preserve a relative URL only when it resolves to the page Origin; otherwise return the fully resolved API URL:

```ts
if (!isHttp || !isAuthorizedOrigin || url.username || url.password || url.search || url.hash) return undefined;
if (!endpointPattern.test(url.pathname)) return undefined;
return isRelative && url.origin === pageOrigin ? value : url.href;
```

Pass `apiBaseUrl` to the editing-state `EvidencePreview` in `HomeArtboard`:

```tsx
<EvidencePreview
  apiBaseUrl={apiBaseUrl}
  displayMode={evidenceDisplayMode}
  slots={evidenceSlots}
  assetPreviews={assetPreviews}
  onSelectSlot={selectEvidenceSlot}
  onRemoveSlot={removeEvidenceSlot}
/>
```

- [ ] **Step 4: Run the component tests and commit**

```powershell
npm --prefix frontend test -- --run src/components/EvidencePreview.test.tsx src/components/HomeArtboard.test.tsx
git add frontend/src/components/EvidencePreview.tsx frontend/src/components/EvidencePreview.test.tsx frontend/src/components/HomeArtboard.tsx frontend/src/components/HomeArtboard.test.tsx
git commit -m "fix(frontend): resolve trusted api image urls"
```

### Task 3: Restore active tasks and expose truthful service readiness

**Files:**
- Modify: `frontend/src/lib/api.test.ts`
- Modify: `frontend/src/lib/api.ts`
- Modify: `frontend/src/App.test.tsx`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/components/HomeArtboard.test.tsx`
- Modify: `frontend/src/components/HomeArtboard.tsx`

- [ ] **Step 1: Add RED API tests for readiness**

Define a readiness DTO and client whose meaningful result distinguishes 200 from 503:

```ts
export interface ServiceReadiness {
  status: 'ready' | 'not_ready';
  checks: Record<string, string>;
}
```

Tests must assert `credentials: 'include'`, development-header isolation, a parsed 200 response, a parsed 503 `not_ready` response, and rejection for other errors.

- [ ] **Step 2: Add RED App tests for refresh recovery and connection labels**

Mock `/tasks` with newest-first items containing a `running` task and assert bootstrap selects it, reads its snapshot, and starts SSE without navigating away. Add independent states asserting `连接中`, `服务不可用`, `Worker 未就绪`, and `服务已连接`.

```ts
const active = tasks.items.find((task) => !isTerminal(task.state));
expect(streamTaskEvents).toHaveBeenCalledWith(
  expect.anything(), active?.task_id, expect.any(Function), expect.any(AbortSignal), undefined,
);
```

- [ ] **Step 3: Run the focused tests and observe RED**

```powershell
npm --prefix frontend test -- --run src/lib/api.test.ts src/App.test.tsx src/components/HomeArtboard.test.tsx
```

Expected: FAIL because no readiness client or active-task restoration exists and the header label is fixed.

- [ ] **Step 4: Implement the minimal readiness and recovery flow**

Add `getServiceReadiness(config)` to `api.ts`. For status 200 or 503 parse and return the body; for all other responses reuse `parseResponse` so network/auth failures stay errors:

```ts
export async function getServiceReadiness(config: ApiConfig): Promise<ServiceReadiness> {
  const response = await fetch(endpoint(config, '/api/v1/health/ready'), {
    headers: headers(config),
    credentials: 'include',
  });
  if (response.status === 200 || response.status === 503) {
    return response.json() as Promise<ServiceReadiness>;
  }
  return parseResponse<ServiceReadiness>(response);
}
```

In `App.tsx`, maintain:

```ts
type ConnectionState = 'connecting' | 'connected' | 'degraded' | 'offline';
const [connectionState, setConnectionState] = useState<ConnectionState>('connecting');
```

Make `refreshResourceHistory` return the fetched snapshots in addition to updating presentation state:

```ts
const tasks = (await listTasks(bootstrapConfig, 20)).items.slice(0, 20);
// existing history state update
return tasks;
```

After Session and Conversation recovery, await that bounded task list once, choose the first nonterminal task, set both `taskIdRef.current` and `taskId`, and let the existing task effect restore snapshot/SSE:

```ts
const tasks = await refreshResourceHistory();
const active = tasks.find((task) => !isTerminal(task.state));
if (active && !disposed) {
  taskIdRef.current = active.task_id;
  setTaskId(active.task_id);
}
```

Map the connection state to a `connectionLabel` prop on `HomeArtboard`; do not add polling.

- [ ] **Step 5: Run focused tests and commit**

```powershell
npm --prefix frontend test -- --run src/lib/api.test.ts src/App.test.tsx src/components/HomeArtboard.test.tsx
git add frontend/src/lib/api.ts frontend/src/lib/api.test.ts frontend/src/App.tsx frontend/src/App.test.tsx frontend/src/components/HomeArtboard.tsx frontend/src/components/HomeArtboard.test.tsx
git commit -m "fix(frontend): restore active task and service status"
```

### Task 4: Render backend failure and Fake-result truth correctly

**Files:**
- Modify: `frontend/src/components/TaskArtboard.test.tsx`
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Modify: `frontend/src/components/ResultWorkbench.test.tsx`
- Modify: `frontend/src/components/ResultWorkbench.tsx`

- [ ] **Step 1: Add RED tests using real TaskSnapshot result shapes**

Use a failed snapshot with:

```ts
result: {
  error_code: 'EXECUTION_FAILED',
  message: '任务执行失败，请查看受保护的服务端日志。',
},
```

Assert the safe message is displayed. Add completed snapshots with `result.mock === true` and without `mock`; assert Fake renders `模拟结果` / `模拟任务`, while unknown/real renders neutral `模型结果` / `后端任务结果` and never `REAL MODEL RESULT` or `真实任务`.

- [ ] **Step 2: Run focused tests and observe RED**

```powershell
npm --prefix frontend test -- --run src/components/TaskArtboard.test.tsx src/components/ResultWorkbench.test.tsx
```

- [ ] **Step 3: Implement truthful presentation props**

Read the failure from `snapshot.result` only:

```ts
function snapshotErrorMessage(snapshot: TaskSnapshot): string | null {
  const message = snapshot.result?.message;
  return typeof message === 'string' && message.trim() ? message : null;
}
```

Pass `mock={snapshot.result?.mock === true}` to every `ResultWorkbench`. Add an optional `mock` prop and choose the eyebrow prefix from that boolean. Use the same boolean in `TaskEvidenceContent` for its data-source label.

- [ ] **Step 4: Run focused tests and commit**

```powershell
npm --prefix frontend test -- --run src/components/TaskArtboard.test.tsx src/components/ResultWorkbench.test.tsx
git add frontend/src/components/TaskArtboard.tsx frontend/src/components/TaskArtboard.test.tsx frontend/src/components/ResultWorkbench.tsx frontend/src/components/ResultWorkbench.test.tsx
git commit -m "fix(frontend): display truthful task outcomes"
```

### Task 5: Remove PowerShell command-string interpolation

**Files:**
- Modify: `scripts/test-launch-starvision-real.ps1`
- Modify: `scripts/launch-starvision-real.ps1`

- [ ] **Step 1: Add RED launcher assertions**

Assert production startup no longer contains service `-Command` arguments and validate a legal repository-relative data path containing an apostrophe:

```powershell
Assert-True ($launcherText -notmatch '(?m)^\s*\$(apiCommand|workerCommand|frontendCommand)\s*=') 'Services must not build command strings.'
Assert-True ($launcherText -notmatch "'-Command'") 'Services must use direct process arguments.'
$quotedPathOutput = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $launcherPath -ValidateOnly -PythonExe $pythonCommand.Source -RuntimeDataPath "backend/runtime-data-'quote'" 2>&1
Assert-True ($LASTEXITCODE -eq 0) "Apostrophes in relative runtime paths must be safe."
```

- [ ] **Step 2: Run the launcher test and observe RED**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/test-launch-starvision-real.ps1
```

- [ ] **Step 3: Start executables directly with inherited scoped environment**

Create a helper that temporarily applies an environment hashtable, invokes `Start-Process -FilePath ... -ArgumentList ...`, and restores all previous values in `finally`. Use it for API, Worker, and npm; do not construct executable command text:

```powershell
function Start-ProcessWithEnvironment {
    param(
        [Parameter(Mandatory)][string]$FilePath,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [Parameter(Mandatory)][string[]]$ArgumentList,
        [Parameter(Mandatory)][hashtable]$Environment
    )
    $previous = @{}
    try {
        foreach ($name in $Environment.Keys) {
            $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, [string]$Environment[$name], 'Process')
        }
        Start-Process -FilePath $FilePath -WorkingDirectory $WorkingDirectory -ArgumentList $ArgumentList
    }
    finally {
        foreach ($name in $Environment.Keys) {
            [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
        }
    }
}
```

```powershell
Start-ProcessWithEnvironment -FilePath $resolvedPython -WorkingDirectory $projectRoot -ArgumentList @('-m', 'uvicorn', 'backend.api.main:app', '--host', '127.0.0.1', '--port', "$ApiPort") -Environment @{ STARVISION_BACKEND_DATA_ROOT = $RuntimeDataPath; STARVISION_BACKEND_ALLOWED_ORIGINS = $frontendUrl }
```

- [ ] **Step 4: Run launcher tests and commit**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/test-launch-starvision-real.ps1
git add scripts/launch-starvision-real.ps1 scripts/test-launch-starvision-real.ps1
git commit -m "fix(launcher): pass service paths without command strings"
```

### Task 6: Align backend runtime state and finish narrow type cleanup

**Files:**
- Modify: `backend/tests/test_module_catalog.py`
- Modify: `backend/api/app.py`
- Modify: `backend/tests/test_task_worker.py`
- Modify: `backend/worker/task_worker.py`
- Modify: `frontend/src/lib/module-contract.ts`
- Modify: `frontend/src/lib/module-contract.test.ts`

- [ ] **Step 1: Add RED runtime consistency tests**

For recent real idle/ready, busy, stale, fake, error, and stopping heartbeats, request both `/api/v1/modules` and `/api/v1/runtime` and assert each target module has the same `runtime_state`.

```py
catalog_state = next(item for item in client.get('/api/v1/modules').json()['items'] if item['name'] == module_name)['runtime_state']
runtime_state = next(item for item in client.get('/api/v1/runtime').json()['modules'] if item['name'] == module_name)['runtime_state']
assert runtime_state == catalog_state
```

- [ ] **Step 2: Run the backend test and observe RED**

```powershell
python -m pytest backend/tests/test_module_catalog.py -q --basetemp .tmp/pr48-module-runtime-red
```

- [ ] **Step 3: Reuse the shared runtime-state helper**

Replace the inline `/runtime` expression with:

```py
"runtime_state": _module_runtime_state(
    name,
    heartbeat,
    effective_settings.worker_freshness_seconds,
),
```

No other backend production file may be edited without user approval.

- [ ] **Step 4: Add observer types and deduplicate the frontend asset type**

Import `Sequence`, `TaskPlan`, and `ExecutionStep`, then type all `_WorkerExecutionObserver` callbacks. In `module-contract.ts`, import `AssetReference` from `./api` instead of declaring it again; preserve the public re-export only if existing callers require it.

- [ ] **Step 5: Run focused backend/frontend tests and commit**

```powershell
python -m pytest backend/tests/test_module_catalog.py backend/tests/test_task_worker.py -q --basetemp .tmp/pr48-backend-focused
npm --prefix frontend test -- --run src/lib/module-contract.test.ts
git add backend/api/app.py backend/tests/test_module_catalog.py backend/worker/task_worker.py backend/tests/test_task_worker.py frontend/src/lib/module-contract.ts frontend/src/lib/module-contract.test.ts
git commit -m "fix(runtime): align status contracts and observer types"
```

### Task 7: Run release gates, update evidence, and update PR #48

**Files:**
- Modify if counts change: `frontend/README.md`
- Modify if counts change: `frontend/联调指南.md`

- [ ] **Step 1: Run all fresh gates**

```powershell
npm --prefix frontend test -- --run
npm --prefix frontend run build
python -m pytest backend/tests -q --basetemp .tmp/pr48-backend-full
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/test-launch-starvision-real.ps1
git diff --check origin/main...HEAD
```

Expected: all commands exit 0; report exact test counts and any known non-failing warnings.

- [ ] **Step 2: Re-run clean npm ci in a fresh temporary directory**

Copy only the frontend package manifests and run `npm ci --ignore-scripts`; remove that exact temporary directory afterward.

- [ ] **Step 3: Update verification counts only from fresh output**

If test counts changed, replace only the documented numeric evidence and retain the explicit boundary that this run does not execute real CUDA inference.

- [ ] **Step 4: Inspect scope and cleanup**

Confirm only approved source/test/docs/launcher files are tracked, `frontend/dist` and this run's exact temporary directories are absent, and unrelated user files remain untouched.

- [ ] **Step 5: Push and update PR #48**

```powershell
git push origin codex/frontend
```

Post a concise PR update listing the resolved P1/P2 items, exact gate counts, and the two backend production files changed under prior approval.
