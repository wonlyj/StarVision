# Frontend Directory Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clean generated and unreferenced frontend files, then document every maintained frontend directory and file without changing runtime behavior.

**Architecture:** Keep the existing Vite/React file layout intact. Treat `src/`, `public/`, and `public/local-assets/` as maintained product directories; treat dependency installs, local environment files, test caches, and compiler outputs as generated or machine-local. Use the existing `assets.ts` registry as the source of truth for static-image references.

**Tech Stack:** React, TypeScript, Vite, Vitest, PowerShell, Git.

---

### Task 1: Prove deletion candidates are unused

**Files:**
- Verify: `frontend/src/assets.ts`
- Verify: `frontend/src/**`
- Verify: `frontend/public/local-assets/evidence.png`
- Verify: `frontend/public/local-assets/right-floor.png`
- Verify: `frontend/public/local-assets/current-step.png`
- Verify: `frontend/public/local-assets/checkmark.png`

- [ ] **Step 1: Run an exact reference scan before deleting files**

Run:

```powershell
rg -n -e 'evidence\.png' -e 'right-floor\.png' -e 'current-step\.png' -e 'checkmark\.png' -e 'localAssets\.evidence\b' -e 'localAssets\.rightFloor\b' -e 'localAssets\.currentStep\b' -e 'localAssets\.checkmark\b' frontend -g '!frontend/node_modules/**' -g '!frontend/dist/**' -g '!frontend/.pytest_cache/**'
```

Expected: the only matches are the four registry values in `frontend/src/assets.ts`.

- [ ] **Step 2: Record the generated-file boundary**

Run:

```powershell
git check-ignore -v frontend/.pytest_cache frontend/tsconfig.node.tsbuildinfo frontend/tsconfig.tsbuildinfo frontend/vite.config.js frontend/vite.config.d.ts frontend/.env.local frontend/node_modules
```

Expected: `.pytest_cache`, build metadata, generated Vite files, `.env.local`, and `node_modules` are ignored. Only cache and compiler/Vite outputs are deletion targets; `.env.local` and `node_modules` remain untouched.

- [ ] **Step 3: Commit no code in this task**

This task is evidence gathering only. Leave the worktree unchanged.

### Task 2: Remove exact generated files and unreferenced asset registrations

**Files:**
- Modify: `frontend/src/assets.ts`
- Delete: `frontend/.pytest_cache/`
- Delete: `frontend/tsconfig.node.tsbuildinfo`
- Delete: `frontend/tsconfig.tsbuildinfo`
- Delete: `frontend/vite.config.js`
- Delete: `frontend/vite.config.d.ts`
- Delete: `frontend/public/local-assets/evidence.png`
- Delete: `frontend/public/local-assets/right-floor.png`
- Delete: `frontend/public/local-assets/current-step.png`
- Delete: `frontend/public/local-assets/checkmark.png`
- Test: `frontend/src/assets.test.ts`

- [ ] **Step 1: Add a regression assertion for the retained asset registry**

Update `frontend/src/assets.test.ts` so the test asserts the registry contains the retained keys and does not expose the removed keys:

```ts
expect(localAssets).not.toHaveProperty('evidence');
expect(localAssets).not.toHaveProperty('rightFloor');
expect(localAssets).not.toHaveProperty('currentStep');
expect(localAssets).not.toHaveProperty('checkmark');
```

- [ ] **Step 2: Run the focused test and observe the initial failure**

Run:

```powershell
npm --prefix frontend test -- --run src/assets.test.ts
```

Expected: FAIL because the four keys still exist in `localAssets`.

- [ ] **Step 3: Remove only the four unused `localAssets` fields**

Delete the following lines from `frontend/src/assets.ts`:

```ts
evidence: `${source}/evidence.png`,
rightFloor: `${source}/right-floor.png`,
currentStep: `${source}/current-step.png`,
checkmark: `${source}/checkmark.png`,
```

- [ ] **Step 4: Delete resolved local targets only**

Resolve each listed file path under `frontend/`, verify it is inside the repository, then delete only these explicit paths. Do not use wildcards or remove `node_modules` or `.env.local`.

```powershell
Remove-Item -LiteralPath frontend/.pytest_cache -Recurse -Force
Remove-Item -LiteralPath frontend/tsconfig.node.tsbuildinfo -Force
Remove-Item -LiteralPath frontend/tsconfig.tsbuildinfo -Force
Remove-Item -LiteralPath frontend/vite.config.js -Force
Remove-Item -LiteralPath frontend/vite.config.d.ts -Force
Remove-Item -LiteralPath frontend/public/local-assets/evidence.png -Force
Remove-Item -LiteralPath frontend/public/local-assets/right-floor.png -Force
Remove-Item -LiteralPath frontend/public/local-assets/current-step.png -Force
Remove-Item -LiteralPath frontend/public/local-assets/checkmark.png -Force
```

- [ ] **Step 5: Run the focused test and reference scan**

Run:

```powershell
npm --prefix frontend test -- --run src/assets.test.ts
rg -n -e 'evidence\.png' -e 'right-floor\.png' -e 'current-step\.png' -e 'checkmark\.png' -e 'localAssets\.evidence\b' -e 'localAssets\.rightFloor\b' -e 'localAssets\.currentStep\b' -e 'localAssets\.checkmark\b' frontend -g '!frontend/node_modules/**' -g '!frontend/dist/**' -g '!frontend/.pytest_cache/**'
```

Expected: the test passes and the scan returns no matches.

- [ ] **Step 6: Commit the cleanup slice**

```powershell
git add -- frontend/src/assets.ts frontend/src/assets.test.ts frontend/public/local-assets/evidence.png frontend/public/local-assets/right-floor.png frontend/public/local-assets/current-step.png frontend/public/local-assets/checkmark.png
git commit -m "chore(frontend): remove generated and unused assets"
```

### Task 3: Add maintained-directory READMEs

**Files:**
- Modify: `frontend/README.md`
- Create: `frontend/public/README.md`
- Create: `frontend/public/local-assets/README.md`
- Create: `frontend/src/README.md`
- Create: `frontend/src/components/README.md`
- Create: `frontend/src/lib/README.md`

- [ ] **Step 1: Add a root directory map to `frontend/README.md`**

Document the roles of `src/`, `public/`, `package.json`, `vite.config.ts`, TypeScript configuration, `.env.example`, Chinese integration documents, and ignored machine-local files. Preserve the existing startup and integration instructions.

- [ ] **Step 2: Write `frontend/public/README.md`**

State that Vite serves this directory at site root, that static URLs begin with `/`, and that `local-assets/` is the maintained user-provided visual-material collection.

- [ ] **Step 3: Write `frontend/public/local-assets/README.md`**

List each retained PNG and its current UI purpose:

```text
logo.png — product logo
resource.png — resource-bay icon
new-task.png — new-task button icon
sidebar-change.png/sidebar-count.png/sidebar-vqa.png — primary shortcut icons
hero-satellite.png — main satellite hero background
topography.png/target.png — terrain and targeting motifs
card-change.png/card-vqa.png/card-count.png — homepage task cards
composer-upload.png/composer-model.png/composer-send.png — composer action icons
right-background.png/evidence-card-background.png — evidence column backgrounds
upload-icon.png — upload empty-state icon
info.png/status-dot.png/workspace.png — information, status, and workspace icons
```

Also state that the source registry is `frontend/src/assets.ts`, so an asset must be registered and referenced before being retained.

- [ ] **Step 4: Write `frontend/src/README.md`**

Describe `main.tsx` as the React mount entry, `App.tsx` as session/task orchestration, `App.css` as global layout/style, and `assets.ts` as static asset URL registry. Link to `components/README.md` and `lib/README.md`.

- [ ] **Step 5: Write `frontend/src/components/README.md`**

Document each production component and its companion test:

```text
DashboardChrome — persistent header/sidebar and recent tasks
HomeArtboard — editing form and same-page task shell
TaskArtboard — running, terminal, result, and evidence task slots
EvidencePreview — source evidence, overlays, semantic comparison, zoom entry
ImageLightbox — accessible full-size image dialog
ResourceBay — modules, current evidence, and history panel
ResultWorkbench — standardized eight-module result content
```

- [ ] **Step 6: Write `frontend/src/lib/README.md`**

Document `api.ts`, `module-contract.ts`, `home-task.ts`, `task-state.ts`, `result-presentation.ts`, `layout.ts`, and `viewport.ts`; group every `*.test.ts` with the module it verifies.

- [ ] **Step 7: Verify README coverage**

Run:

```powershell
@('frontend/README.md','frontend/public/README.md','frontend/public/local-assets/README.md','frontend/src/README.md','frontend/src/components/README.md','frontend/src/lib/README.md') | ForEach-Object { if (!(Test-Path -LiteralPath $_)) { throw "Missing README: $_" } }
```

Expected: command exits successfully without output.

- [ ] **Step 8: Commit the documentation slice**

```powershell
git add -- frontend/README.md frontend/public/README.md frontend/public/local-assets/README.md frontend/src/README.md frontend/src/components/README.md frontend/src/lib/README.md
git commit -m "docs(frontend): document maintained directories"
```

### Task 4: Verify behavior and clean post-build outputs

**Files:**
- Verify: `frontend/**`

- [ ] **Step 1: Run the complete frontend test suite**

Run:

```powershell
npm --prefix frontend test -- --run
```

Expected: all Vitest files pass.

- [ ] **Step 2: Run the production build**

Run:

```powershell
npm --prefix frontend run build
```

Expected: `tsc -b && vite build` exits with code 0.

- [ ] **Step 3: Remove only post-build generated outputs**

Delete only the generated `frontend/dist/`, `frontend/*.tsbuildinfo`, `frontend/vite.config.js`, and `frontend/vite.config.d.ts` files created by the verification command. Keep source configuration `vite.config.ts`.

- [ ] **Step 4: Verify the final patch boundary**

Run:

```powershell
git diff --check HEAD~2..HEAD
git status --short
```

Expected: no whitespace errors; only intentional cleanup/documentation changes plus pre-existing user worktree items are present.

- [ ] **Step 5: Report exact removals and recovery path**

State that removed caches and compiler outputs regenerate through test/build commands. State that removed static images can only be recovered from Git history or the original user-provided asset source, because they are no longer retained locally.
