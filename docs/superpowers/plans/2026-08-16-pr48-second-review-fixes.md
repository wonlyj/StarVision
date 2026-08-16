# PR #48 Second Review Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resolve the three remaining P2 review findings and the actionable P3 cleanup without broad refactoring.

**Architecture:** Reuse existing bounded lifecycle refreshes, make result provenance conservative, and add an authenticated image-source adapter only for development Header mode. Keep normal Cookie image loading unchanged and preserve the existing controlled URL allowlist.

**Tech Stack:** React 19, TypeScript, Vitest, FastAPI/Python, PowerShell, Git.

---

### Task 1: Refresh readiness at runtime boundaries

**Files:**
- Modify: `frontend/src/App.tsx`
- Test: `frontend/src/App.test.tsx`

- [ ] Add a failing App test where readiness changes from `not_ready` to `ready` after opening ResourceBay or retrying modules.
- [ ] Run `npm test -- --run src/App.test.tsx` and verify the stale label failure.
- [ ] Add one stable callback that invokes both `loadModuleCatalog` and `loadServiceReadiness`; use it at bootstrap, task acceptance, first terminal snapshot, immediate terminal cancellation, module retry, and ResourceBay open.
- [ ] Re-run the focused test and verify the new label appears without repeated polling.
- [ ] Commit only App implementation and tests.

### Task 2: Make result provenance conservative

**Files:**
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Modify: `frontend/src/components/ResultWorkbench.tsx`
- Test: `frontend/src/components/TaskArtboard.test.tsx`
- Test: `frontend/src/components/ResultWorkbench.test.tsx`

- [ ] Add failing tests proving `mock:false` and missing `mock` remain neutral while `mock:true` is labelled simulated.
- [ ] Run the two focused test files and verify the current false-to-real mapping fails.
- [ ] Change TaskArtboard provenance mapping so only `true` is special; keep ResultWorkbench's real label dormant for a future trusted contract or reduce the union to mock/unknown.
- [ ] Re-run both focused tests and commit the four scoped files.

### Task 3: Authenticate protected images in development Header mode

**Files:**
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/components/HomeArtboard.tsx`
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Modify: `frontend/src/components/EvidencePreview.tsx`
- Test: `frontend/src/components/EvidencePreview.test.tsx`
- Test: `frontend/src/components/HomeArtboard.test.tsx`
- Test: `frontend/src/components/TaskArtboard.test.tsx`

- [ ] Add failing tests that configure a development Session ID and assert protected input/result/mask images are fetched with `X-Session-ID` and `credentials: include` before rendering a Blob URL.
- [ ] Add a regression proving Cookie mode still uses the controlled URL directly and performs no authenticated image fetch.
- [ ] Run focused tests and verify Header mode currently fails with a raw protected URL.
- [ ] Pass the optional development Session ID down from App and implement an abortable authenticated image hook with deterministic Object URL cleanup.
- [ ] Apply the hook to source images, masks, and generated output images while preserving the URL allowlist and lightbox load gating.
- [ ] Re-run focused tests and commit only the scoped frontend files.

### Task 4: Complete P3 cleanup

**Files:**
- Modify: `backend/worker/task_worker.py`
- Modify: `frontend/src/assets.ts`
- Modify: `frontend/src/assets.test.ts`
- Delete: `frontend/public/local-assets/evidence.png`
- Delete: `frontend/public/local-assets/right-floor.png`
- Delete: `frontend/public/local-assets/current-step.png`
- Delete: `frontend/public/local-assets/checkmark.png`

- [ ] Add a failing source-level assertion or inspect the coding-standard test path for the missing observer docstrings.
- [ ] Add docstrings to all four public observer methods.
- [ ] Change the asset registry test first so the four deprecated fields must be absent, then verify it fails.
- [ ] Remove the four fields and exact files; run asset and Worker tests.
- [ ] Commit cleanup without touching unrelated assets.

### Task 5: Documentation and release gates

**Files:**
- Modify: `frontend/README.md`
- Modify: `frontend/联调指南.md`
- Modify: `frontend/待完成接口与联调事项.md`

- [ ] Update development Header documentation to describe authenticated Blob loading and remove any `mock:false` real-result claim.
- [ ] Run clean `npm ci --ignore-scripts`, full frontend tests, production build, full backend tests, Python compileall, launcher portability tests, and `git diff --check`.
- [ ] Record exact fresh counts, remove only task-created `dist` and temporary test directories, and commit documentation.
- [ ] Push `codex/frontend`; PR #48 updates in place without creating another PR.
