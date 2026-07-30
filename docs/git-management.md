# Git 仓库管理约束

> **适用对象**: 全体队员 + 所有 AI 编程 Agent  
> **强制执行**: 违反以下规则将导致 PR 被拒绝合并  
> **版本**: v1.1 | 2026年7月31日

---

## 目录

1. [最高优先级规则](#1-最高优先级规则)
2. [分支管理](#2-分支管理)
3. [提交规范](#3-提交规范)
4. [AI Agent 特别约束](#4-ai-agent-特别约束)
5. [代码审查流程](#5-代码审查流程)
6. [违规处理](#6-违规处理)
7. [快速参考卡片](#7-快速参考卡片)

---

## 1. 最高优先级规则

```
┌────────────────────────────────────────────────────────────┐
│                                                            │
│   🚫 禁止直接 push 到 main 分支                             │
│   🚫 禁止 force push 到任何分支                              │
│   🚫 禁止删除远程分支                                       │
│   🚫 禁止修改其他队员负责的 modules/ 目录                     │
│   🚫 禁止上传训练中间权重文件                                  │
│   ✅ 只能 push 到自己的 feature 分支                          │
│   ✅ 合并到 main 必须通过 Pull Request + 至少1人 Review       │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

### 为什么这些规则重要

| 规则 | 违反后的后果 |
|------|------------|
| push 到 main | 未 Review 的代码直接进入主干，可能引入 bug、破坏现有功能 |
| force push | 覆盖远程历史，队友的提交可能永久丢失 |
| 删除远程分支 | 队友正在开发的分支被删除，工作进度丢失 |
| 修改他人模块 | 接口不兼容、Schema 不一致、测试失败 |
| AI Agent 擅自 push | AI 可能提交了未经人审核的错误代码到仓库 |

---

## 2. 分支管理

### 2.1 分支命名规则

```
feat/<模块名>     新功能
fix/<模块名>      Bug修复
docs/<主题>       文档更新
refactor/<模块名> 重构
```

### 2.2 各队员的分支

| 队员 | 分支1 | 分支2 |
|------|------|------|
| 队员B | `feat/change-detection` | `feat/change-captioning` |
| 队员C | `feat/image-captioning` | `feat/visual-qa` |
| 队员D | `feat/visual-grounding` | `feat/object-counting` |

### 2.3 分支操作命令（合法 vs 非法）

```bash
# ✅ 合法操作
git checkout feat/change-detection         # 切换到自己的分支
git push origin feat/change-detection      # push 到自己的分支
git pull origin main                       # 从 main 拉取最新代码
git checkout -b feat/new-module main      # 从 main 创建新分支

# 🚫 非法操作（绝对禁止）
git push origin main                       # ❌ 直接 push main
git push --force                           # ❌ 强制推送
git push origin --delete feat/xxx          # ❌ 删除远程分支
git push --all                             # ❌ 推送所有分支
```

### 2.4 日常开发工作流

```bash
# 每天开始工作前 —— 同步 main 的最新代码
git checkout feat/change-detection         # 切换到自己的分支
git pull origin main --rebase              # 把 main 的最新改动合并过来

# 开发过程中 —— 频繁提交到自己的分支
git add modules/change_detection/
git commit -m "feat(change_detection): ..."
git push origin feat/change-detection

# 模块开发完成 —— 在 GitHub 上创建 Pull Request
# 至少1位队员 Review 通过后 → Merge 到 main
```

### 2.5 权重文件管理

| 阶段 | 操作 | 说明 |
|------|------|------|
| **日常训练** | ❌ 不上传 | 训练中间产物（.pth/.safetensors）放本地，重训即变，无需版本管理 |
| **队内共享** | U盘/群文件 | 队友之间互相拷贝 `modules/<模块>/weights/` 目录 |
| **最终发布** | 队长决定 | Git LFS、Release、模型 Hub 或离线包均需在最终发布前审批 |

#### 训练阶段（不上传）

队员训练期间，权重文件统一放在本地：

```
modules/<模块>/weights/
├── lora_adapter/              ← LoRA 模块产物（大小以实测为准）
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── change_detector.pth        ← 独立模块产物
└── ...
```

这些文件**不提交**，因为：
- 每次重训都会变化，没有版本管理意义
- 权重和 sidecar 体积随模块变化，频繁 push 会污染代码审查和发布身份
- `.gitignore` 已排除 `*.pth` `*.pt` `*.safetensors` `*.ckpt`

#### 最终发布阶段

所有模块评测通过后，队长统一冻结最终权重 SHA256、默认文件名、发布介质和下载说明。普通
Git 继续不提交权重。只有队长明确选择 Git LFS 并完成仓库容量、带宽和许可证评估后，才可
建立单独发布分支和 PR；不得直接在 `main` 上执行 `git add modules/*/weights/`。

#### 基座模型（永远不上传）

Qwen2-VL-2B-Instruct（4.2GB）**永远不进入仓库**。队员从 ModelScope 下载或 U盘互传。

### 2.6 文件删除与团队同步

Git 通过提交记录“已跟踪文件被删除”。删除共享文件时：

```bash
git switch -c docs/<topic>
git rm path/to/tracked-file
git commit -m "docs(scope): remove obsolete file"
git push origin docs/<topic>
# 通过 PR 合入 main
```

队员在本地 `main` 工作区干净时同步：

```bash
git fetch origin
git switch main
git pull --ff-only origin main
```

新 `main` 中已经删除的**已跟踪文件**会在本地自动移除。以下情况不会被 pull 静默清理：

- 队员已修改该文件但未提交：Git 通常拒绝 pull 或产生 modify/delete 冲突，应先提交、stash
  或另存；
- 文件是 untracked 或 ignored：Git 不负责删除；
- 目录为空：Git 不跟踪空目录，其他电脑上的自建空目录可以继续存在。

需要检查未跟踪文件时先运行 `git clean -nd` 预览；未经逐项确认不得运行破坏性的 clean。
是否与远端提交同步可用 `git rev-list --left-right --count main...origin/main` 验证，但该命令
不代表本地工作区没有未提交或未跟踪文件，仍须同时检查 `git status --short`。

---

## 3. 提交规范

### 3.1 提交信息格式

```
<type>(<scope>): <简短描述>

<详细说明（可选）>
```

### 3.2 type 类型

| type | 含义 | 示例 |
|------|------|------|
| `feat` | 新功能 | `feat(change_detection): implement TinyCD backbone` |
| `fix` | Bug修复 | `fix(base_module): correct inference_time_ms calculation` |
| `docs` | 文档 | `docs(readme): add installation guide` |
| `test` | 测试 | `test(visual_qa): add refusal mechanism test cases` |
| `refactor` | 重构 | `refactor(agent): simplify intent parser` |
| `style` | 格式 | `style(change_detection): apply black formatting` |
| `chore` | 工具/构建 | `chore: update requirements.txt` |

### 3.3 scope 范围

| scope | 对应目录 |
|-------|---------|
| `change_detection` | `modules/change_detection/` |
| `change_captioning` | `modules/change_captioning/` |
| `image_captioning` | `modules/image_captioning/` |
| `visual_qa` | `modules/visual_qa/` |
| `visual_grounding` | `modules/visual_grounding/` |
| `object_counting` | `modules/object_counting/` |
| `orchestrator` | `orchestrator/` |
| `shared` | `shared/` |
| `configs` | `configs/` |
| `docs` | `docs/` |
| `base_module` | `modules/base_module.py` |

### 3.4 正确 vs 错误示例

```bash
# ✅ 正确
git commit -m "feat(change_detection): implement TinyCD backbone with FPN neck"
git commit -m "fix(base_module): correct inference_time_ms calculation"
git commit -m "docs(readme): add Windows installation guide"
git commit -m "test(visual_qa): add refusal mechanism test cases"

# 🚫 错误
git commit -m "update"              # 太模糊
git commit -m "fix bug"            # 太模糊
git commit -m "WIP"                # 无意义
git commit -m "修改了一些东西"       # 中文 + 模糊
```

---

## 4. AI Agent 特别约束

> ⚠️ **本节是给队员启动 Claude Code 时必须传达给 Agent 的约束。每个队员在粘贴 AGENT_PROMPT.md 时，必须确保 Agent 遵守以下规则。**

### 4.1 Agent 必须遵守的核心约束

```
【Agent Git 约束】
1. 绝对不能执行 git push 到 main 分支。
   - 你的分支是: feat/<你的模块名>
   - 只能执行: git push origin feat/<你的模块名>
   - 绝对禁止: git push origin main

2. 绝对不能执行 force push。
   - git push --force → 禁止
   - git push --force-with-lease → 禁止

3. 绝对不能删除远程分支。
   - git push origin --delete → 禁止

4. 绝对不能修改其他队员的目录。
   - 你的工作范围: modules/<你的模块>/、docs/（仅自己的文档）
   - 禁止修改: modules/<其他模块>/、orchestrator/、shared/、configs/

5. 提交前必须获得队员确认。
   - Agent 完成代码修改后，先让队员 Review 改动
   - 队员确认后再执行 git commit 和 git push

6. 提交信息必须符合规范。
   - 格式: <type>(<scope>): <英文描述>
   - 示例: feat(change_detection): add distillation training script
```

### 4.2 队员启动 Agent 时加入的约束

每个队员的 `members/队员X/AGENT_PROMPT.md` 已经包含了 Git 约束，但启动时应额外强调：

```
【Git 约束（必须遵守，不可绕过）】
你的所有 Git 操作必须限制在分支 feat/<模块名> 内：
- 只能 push 到: feat/<模块名>
- 绝对不能 push 到: main
- 绝对不能 force push
- 绝对不能删除任何远程分支
- 提交前必须先让我查看改动，不要擅自 push

如果你不确定某个 Git 操作是否安全，先问我，不要自己决定。
```

### 4.3 Agent 误操作的防护

即使 Agent 误执行了不该做的 Git 命令，以下防护层会起效：

```
第1层: Agent prompt 约束      ← Agent 知道不应该做
第2层: GitHub 分支保护规则     ← GitHub 拒绝 push（如已设置）
第3层: 队员 Review            ← 队员在 Agent push 前检查
第4层: PR Code Review         ← 合并到 main 前的最后一道防线
```

---

## 5. 代码审查流程

### 5.1 创建 Pull Request

```
1. 代码开发完成 → git push origin feat/xxx
2. 打开 GitHub 仓库页面
3. 点击 "Compare & pull request"
4. base: main  ←  compare: feat/xxx
5. 填写 PR 标题和描述
6. 在右侧 Reviewer 中 @ 至少一位队员
7. 点击 "Create pull request"
```

### 5.2 PR 通过条件

| 条件 | 说明 |
|------|------|
| 至少 1 人 Approve | 队员或队长通过 Review |
| 无合并冲突 | 与 main 无冲突，或已解决 |
| 模块测试通过 | `pytest modules/<模块>/tests/ -v` |
| 全局契约测试通过 | `pytest orchestrator/tests tests -q --import-mode=importlib` |
| Schema 合规 | 模块 Schema 测试通过，字段与 `docs/schemas/` 一致 |
| 统一入口通过 | 训练/评测 `--dry-run` 和 `scripts/run.py --list-tools` 通过 |
| 动态注册通过 | 类名与 `modules/__init__.py` 的 `MODULE_SPECS` 一致 |
| 提交信息规范 | 符合 §3 的格式 |

### 5.3 合并后

```bash
# 切换回 main 并拉取最新
git checkout main
git pull origin main

# 删除本地已完成的分支（可选）
git branch -d feat/xxx
```

---

## 6. 违规处理

### 6.1 违规等级

| 等级 | 行为 | 处理 |
|------|------|------|
| 🔴 严重 | push 到 main、force push、删除远程分支 | 立即通知队长，PR 关闭，代码回滚 |
| 🟡 中等 | 修改其他队员的模块目录 | PR 被退回，修改由该模块负责人确认后才能重新提交 |
| 🟢 轻微 | 提交信息不规范 | Review 时标记，下次注意 |

### 6.2 回滚操作（仅队长执行）

如果误操作导致 main 被污染：

```bash
# 回滚到上一个正常提交
git revert <错误的commit-hash>
git push origin main

# 或者硬回滚（如果 revert 不可行）
git reset --hard <正确的commit-hash>
git push origin main --force
# ⚠️ force push 到 main 只有队长在紧急情况下可以执行
```

---

## 7. 快速参考卡片

```
┌─────────────────────────────────────────────────────────────────┐
│                    Git 日常操作速查                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  每天开始:                                                       │
│    git checkout feat/<你的模块>                                   │
│    git pull origin main --rebase                                │
│                                                                 │
│  提交代码:                                                       │
│    git add modules/<你的模块>/                                    │
│    git commit -m "feat(scope): description"                     │
│    git push origin feat/<你的模块>                                │
│                                                                 │
│  查看状态:                                                       │
│    git status                                                   │
│    git log --oneline -10                                        │
│                                                                 │
│  🚫 绝对禁止:                                                    │
│    git push origin main          ← 直接推 main                   │
│    git push --force              ← 强制推送                      │
│    git push origin --delete xxx  ← 删除远程分支                   │
│    git add models/Qwen2-VL-2B-Instruct/  ← 添加基座模型           │
│    git add modules/*/weights/    ← 添加训练中间权重              │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

> **相关文档**:
> - [编码规范](coding-standards.md)
> - [合规检查清单](compliance-checklist.md)
> - [CLAUDE.md](../CLAUDE.md) — 项目治理
