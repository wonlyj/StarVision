"""
调度中心 Agent — StarVision Agent

核心职责:
1. 意图解析 — 用户想做什么？
2. 任务分解 — 需要调用哪些模块？
3. 工具选择 — 按依赖顺序调度
4. 结果整合 — 合并多模块输出为自然语言回复

队员A 负责维护。
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from orchestrator.src.tool_registry import ToolRegistry
from orchestrator.src.lazy_loader import LazyModuleLoader
import logging

logger = logging.getLogger(__name__)


@dataclass
class TaskPlan:
    """单个任务的执行计划"""
    tool_name: str
    inputs: Dict[str, Any]
    depends_on: List[str] = field(default_factory=list)
    label: str = ""


@dataclass
class ExecutionStep:
    """执行步骤（含结果）"""
    plan: TaskPlan
    status: str = "pending"  # pending | running | success | failed
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None


class StarVisionAgent:
    """
    星瀚智算调度中心 Agent。

    接收用户自然语言查询 → 分解为工具调用 → 执行 → 整合回复。
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        lazy_loader: Optional[LazyModuleLoader] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.registry = tool_registry
        self.loader = lazy_loader or LazyModuleLoader(tool_registry)
        self.config = config or {}
        logger.info("[Agent] StarVision Agent initialized")
        logger.info(f"[Agent] Available tools: {list(self.registry.list_tools().keys())}")

    def process(self, user_query: str, images: Optional[Dict[str, Any]] = None) -> str:
        """
        主处理流程。

        Args:
            user_query: 用户自然语言查询
            images: 图像字典 {'image_t1': path, ...}

        Returns:
            自然语言回复
        """
        # Step 1: 意图解析
        intent = self._parse_intent(user_query)

        # Step 2: 任务分解 + 生成执行计划
        plan = self._decompose_task(intent, images or {})

        # Step 3: 执行计划（处理依赖关系）
        steps = self._execute_plan(plan)

        # Step 4: 生成回复
        response = self._generate_response(user_query, steps)

        return response

    def _parse_intent(self, query: str) -> Dict:
        """
        使用 MLLM 解析用户意图。

        此处为骨架代码，实际实现需加载 MLLM 进行推理。

        Args:
            query: 用户自然语言查询

        Returns:
            意图字典，如:
            {
                "tasks": ["change_detection", "change_captioning"],
                "target_objects": ["building"],
            }
        """
        # TODO: 队员A 实现 — 调用 MLLM 解析意图
        available_tools = self.registry.list_tools()
        logger.info(f"[Agent] Parsing intent: '{query[:50]}...'")
        logger.info(f"[Agent] Available: {list(available_tools.keys())}")

        # 占位：返回空意图
        return {"tasks": [], "query": query}

    def _decompose_task(self, intent: Dict, images: Dict) -> List[TaskPlan]:
        """
        将意图分解为具体工具调用计划。

        Args:
            intent: _parse_intent 的输出
            images: 用户提供的图像

        Returns:
            有序的 TaskPlan 列表（含依赖关系）
        """
        # TODO: 队员A 实现 — 使用 MLLM 进行任务规划
        plans = []
        for task_name in intent.get("tasks", []):
            plan = TaskPlan(
                tool_name=task_name,
                inputs={**images},
            )
            plans.append(plan)
        return plans

    def _execute_plan(self, plan: List[TaskPlan]) -> List[ExecutionStep]:
        """
        按依赖顺序执行计划。

        支持:
          - 依赖检查（depends_on 先于当前任务执行）
          - 依赖结果注入（前置任务的输出作为当前任务输入）
          - 单任务失败不阻断后续无依赖任务

        Args:
            plan: 有序的 TaskPlan 列表

        Returns:
            ExecutionStep 列表（含执行结果）
        """
        results: Dict[str, Dict] = {}
        steps: List[ExecutionStep] = []

        for task in plan:
            # 检查依赖是否满足
            for dep in task.depends_on:
                if dep not in results:
                    logger.error(
                        f"[Agent] Dependency '{dep}' not satisfied "
                        f"for task '{task.tool_name}'"
                    )
                    step = ExecutionStep(
                        plan=task,
                        status="failed",
                        error=f"Dependency '{dep}' not satisfied",
                    )
                    steps.append(step)
                    continue

            # 注入依赖结果
            inputs = {**task.inputs}
            for dep in task.depends_on:
                inputs[f"_{dep}_result"] = results[dep]

            # 确保模块已加载
            self.loader.ensure_loaded(task.tool_name)

            # 调用工具
            import time
            start = time.time()
            try:
                result = self.registry.call(task.tool_name, inputs)
                duration = round((time.time() - start) * 1000, 2)

                step = ExecutionStep(
                    plan=task,
                    status=result.get("status", "error"),
                    result=result,
                    duration_ms=duration,
                )
                if result.get("status") == "success":
                    results[task.tool_name] = result
            except Exception as e:
                duration = round((time.time() - start) * 1000, 2)
                step = ExecutionStep(
                    plan=task,
                    status="failed",
                    error=str(e),
                    duration_ms=duration,
                )
                logger.error(f"[Agent] {task.tool_name} failed: {e}")

            steps.append(step)

        return steps

    def _generate_response(self, query: str, steps: List[ExecutionStep]) -> str:
        """
        整合所有工具结果，生成自然语言回复。

        Args:
            query: 原始用户查询
            steps: 所有执行步骤

        Returns:
            自然语言回复字符串
        """
        # TODO: 队员A 实现 — 使用 MLLM 生成最终回复
        success_count = sum(1 for s in steps if s.status == "success")
        fail_count = sum(1 for s in steps if s.status == "failed")

        parts = [f"任务完成。成功: {success_count}, 失败: {fail_count}"]
        for step in steps:
            if step.status == "success":
                parts.append(f"\n[{step.plan.tool_name}] ({step.duration_ms}ms)")
                # 提取关键结果字段
                result = step.result or {}
                for key in result:
                    if key not in ("status", "module", "module_version",
                                   "inference_time_ms", "error", "error_type"):
                        val = str(result[key])
                        if len(val) > 200:
                            val = val[:200] + "..."
                        parts.append(f"  {key}: {val}")
            elif step.status == "failed":
                parts.append(f"\n[{step.plan.tool_name}] ❌ {step.error}")

        return "\n".join(parts)
