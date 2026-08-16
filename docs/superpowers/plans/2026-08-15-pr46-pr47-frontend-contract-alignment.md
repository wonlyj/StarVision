# PR #46/#47 Frontend Contract Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align the StarVision Web client with the post-PR #46/#47 OpenAPI request and Artifact result contracts without changing backend code.

**Architecture:** Keep request serialization, module form contracts, result normalization, and visual rendering as separate layers. Treat backend Artifact `download_url` values as authoritative result images for grounding, counting, and segmentation; retain the existing browser overlay only for change detection.

**Tech Stack:** React 19, TypeScript, Vitest, Testing Library, Vite.

---

### Task 1: Public request parameters

**Files:**
- Modify: `frontend/src/lib/module-contract.ts`
- Modify: `frontend/src/lib/module-contract.test.ts`
- Modify: `frontend/src/lib/api.ts`
- Modify: `frontend/src/lib/api.test.ts`

- [ ] **Step 1: Write failing contract tests**

Assert that change detection has only `confidence_threshold`, visual QA has no `question_type`, object counting has no `counting_mode`, scene classification defaults `top_k` to `1`, and `createMessageTask` serializes `response_language: "auto"`.

- [ ] **Step 2: Verify RED**

Run: `npm --prefix frontend test -- --run src/lib/module-contract.test.ts src/lib/api.test.ts`

Expected: failures show the three retired fields, old `top_k=5`, and absent `response_language`.

- [ ] **Step 3: Implement the minimal public contract**

Remove retired fields/defaults, change `top_k` default to `1`, add `responseLanguage?: 'auto' | 'zh' | 'en'` to `CreateTaskInput`, and serialize it as `response_language` with `auto` fallback.

- [ ] **Step 4: Verify GREEN**

Run the Task 1 focused command and require zero failures.

### Task 2: Artifact download URL presentation

**Files:**
- Modify: `frontend/src/lib/result-presentation.ts`
- Modify: `frontend/src/lib/result-presentation.test.ts`

- [ ] **Step 1: Write failing Artifact tests**

Use module results containing `grounding_overlay`, `counting_overlay`, `segmentation_overlay`, `segmentation_preview`, and `segmentation_mask` with distinct `download_url` values. Assert grounding/counting/segmentation choose the authoritative overlay URL and expose no browser annotations; assert change detection still maps `change_mask` and its explicit change annotations.

- [ ] **Step 2: Verify RED**

Run: `npm --prefix frontend test -- --run src/lib/result-presentation.test.ts`

Expected: failures show generated artifact-id URLs, missing overlay selection, and grounding/counting annotations.

- [ ] **Step 3: Implement minimal Artifact selection**

Add `download_url` to `ResultArtifact`, add a `resultImageUrl` presentation field, validate relative/same-origin Artifact content URLs in the renderer, select result kinds by module, and suppress annotations for visual grounding, object counting, and semantic segmentation.

- [ ] **Step 4: Verify GREEN**

Run the Task 2 focused command and require zero failures.

### Task 3: Direct backend result image rendering

**Files:**
- Modify: `frontend/src/components/EvidencePreview.tsx`
- Modify: `frontend/src/components/EvidencePreview.test.tsx`
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Modify: `frontend/src/components/TaskArtboard.test.tsx`
- Modify only if required for existing layout hooks: `frontend/src/App.css`

- [ ] **Step 1: Write failing rendering tests**

Assert the input frame remains present while grounding/counting render one independent backend result frame, segmentation renders input plus `segmentation_overlay`, no annotation/mask layer exists for those three modules, and change detection still renders its existing mask/annotation layer.

- [ ] **Step 2: Verify RED**

Run: `npm --prefix frontend test -- --run src/components/EvidencePreview.test.tsx src/components/TaskArtboard.test.tsx`

Expected: failures show missing direct result frames and existing browser-drawn layers.

- [ ] **Step 3: Implement direct image frames**

Reuse the existing controlled Artifact URL and lightbox behavior to render a peer result frame. Keep semantic input/output comparison. Do not construct canvas/SVG/CSS annotations for grounding, counting, or segmentation.

- [ ] **Step 4: Verify focused and full gates**

Run:

```text
npm --prefix frontend test -- --run
npm --prefix frontend run build
git diff --check
git diff --name-only -- backend
```

Expected: all frontend tests and build pass; diff check is clean; the final command shows no new backend changes from this implementation.
