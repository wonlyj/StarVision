# 星瀚智算 — StarVision

> **面向太空计算的多模态遥感智能解译系统**
> 赛题：XH-202603 | 架构：MLLM调度中心 + 独立任务模块（工具调用式多模态Agent系统）

---

## 快速开始

```bash
# 1. 克隆仓库
git clone <repo-url>
cd StarVision

# 2. 创建虚拟环境
conda create -n starvision python=3.11 -y
conda activate starvision

# 3. 安装依赖
pip install -r requirements.txt

# 4. 验证系统
python -c "from modules.base_module import BaseModule; print('OK')"

# 5. 获取基座模型
# 详见 models/README.md
# 方式A: 从 ModelScope 下载
# 方式B: 团队成员互传（U盘/移动硬盘）
```

## 项目结构

```
StarVision/
├── CLAUDE.md                  # 项目治理（AI Agent 入口）
├── README.md                  # 本文件
├── 约束文档.md                 # 文档索引 + 约束总则
├── 系统的模块化架构.md          # 完整架构设计
├── 模块开发模板.md              # 新模块开发模板
├── 系统资源估算与可行性分析.md    # 资源估算报告
├── .gitignore / .gitattributes
├── requirements.txt
│
├── docs/                      # 项目文档
│   ├── interface-spec.md      # BaseModule 接口规范
│   ├── coding-standards.md    # 编码规范
│   ├── compliance-checklist.md
│   ├── training-guide.md      # 8-bit QLoRA 训练指南
│   ├── git-management.md      # Git 仓库管理约束
│   ├── schemas/               # 模块 JSON Schema
│   └── modules/               # 模块详细设计
│
├── members/                   # 队员定制化文档
│   ├── 队员B/                 # 变化检测 + 变化描述
│   ├── 队员C/                 # 图像描述 + 视觉问答
│   └── 队员D/                 # 视觉定位 + 目标计数
│
├── modules/                   # 任务模块代码
│   ├── base_module.py         # 模块基类（接口契约）
│   ├── change_detection/
│   ├── change_captioning/
│   ├── image_captioning/
│   ├── visual_qa/
│   ├── visual_grounding/
│   └── object_counting/
│
├── orchestrator/              # 调度中心
├── shared/                    # 共享组件
├── configs/                   # 全局配置
├── scripts/                   # 训练/评测脚本
├── models/                    # 模型获取说明
├── datasets/                  # 数据集（不入仓库）
└── tests/                     # 集成测试
```

## 团队成员

| 角色 | 职责 |
|------|------|
| 队员A | 架构负责人 — 调度中心 + 系统集成 |
| 队员B | 变化检测 + 变化描述 |
| 队员C | 图像描述 + 视觉问答 |
| 队员D | 视觉定位 + 目标计数 |

## 文档阅读顺序

1. `CLAUDE.md` — 了解项目治理规则
2. `约束文档.md` — 查看文档索引，按需跳转
3. `docs/interface-spec.md` — 阅读 BaseModule 接口规范
4. `docs/git-management.md` — 阅读 Git 仓库管理约束
5. `members/<你的角色>/README.md` — 查看你的专属开发指南
