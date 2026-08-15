"""
调度中心 Agent — StarVision Agent

核心职责:
1. 意图解析 — 用户想做什么？
2. 任务分解 — 需要调用哪些模块？
3. 工具选择 — 按依赖顺序调度
4. 结果整合 — 合并多模块输出为自然语言回复

支持双路径:
- MLLM 路径: 加载 Qwen2-VL-2B 进行智能意图解析和回复生成
- 规则路径: MLLM 不可用时，基于关键词匹配的规则兜底

队员A 负责维护。
"""

from collections import defaultdict
from typing import Dict, List, Any, Mapping, Optional
from pathlib import Path
import json
import re
import logging
import time

from orchestrator.src.execution import (
    ExecutionContext,
    ExecutionStep,
    PlanValidationError,
    ProcessResult,
    ResultBinding,
    TaskPlan,
)
from orchestrator.src.execution_hooks import (
    CancellationToken,
    ExecutionCancelled,
    ExecutionObserver,
    NeverCancelled,
    NullExecutionObserver,
)
from orchestrator.src.tool_registry import ToolRegistry
from orchestrator.src.lazy_loader import LazyModuleLoader
from orchestrator.src.prompts import (
    SYSTEM_PROMPT,
    INTENT_PARSING_PROMPT,
    RESPONSE_GENERATION_PROMPT,
    RULE_PATTERNS,
    MULTI_WORD_MATCH,
    COMPOSITE_PATTERNS,
)
from shared.attribute_filters import extract_color
from shared.object_labels import extract_object_type
from shared.mllm_runtime import (
    MLLMRuntimeError,
    SharedMLLMRuntime,
    get_shared_mllm_runtime,
)
from shared.spatial_regions import (
    contains_complex_spatial_relation,
    extract_coarse_region_bbox,
)
from shared.text_localization import localize_generated_text

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
# Agent 主类
# ═══════════════════════════════════════════════

class StarVisionAgent:
    """
    星瀚智算调度中心 Agent。

    接收用户自然语言查询 → 分解为工具调用 → 执行 → 整合回复。

    使用方式:
        from orchestrator.src.tool_registry import ToolRegistry
        from orchestrator.src.agent import StarVisionAgent

        registry = ToolRegistry()
        # ... register modules ...
        agent = StarVisionAgent(registry, config={...})
        response = agent.process("图中有多少艘船？", {"image": "path/to/img.png"})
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
        self.system_prompt_template = self._load_system_prompt_template()
        self.last_execution_context: Optional[ExecutionContext] = None

        # ── MLLM 状态 ──
        self.mllm = None
        self.mllm_processor = None  # Qwen2-VL 的图像 processor
        self.mllm_runtime: Optional[SharedMLLMRuntime] = None
        self._mllm_available = False

        # ── 加载 MLLM（可选）──
        self._load_mllm()

        logger.info("[Agent] StarVision Agent initialized")
        logger.info(
            f"[Agent] Available tools: {list(self.registry.list_tools().keys())}"
        )
        logger.info(
            f"[Agent] MLLM: {'loaded' if self._mllm_available else 'unavailable (rule-based fallback)'}"
        )

    # ═══════════════════════════════════════════════
    # MLLM 加载
    # ═══════════════════════════════════════════════

    def _load_mllm(self) -> None:
        """
        加载 Qwen2-VL-2B 模型用于意图解析和回复生成。

        加载策略:
          1. 尝试 INT4 量化（~1.5GB 显存）
          2. 失败 → INT8（~2.5GB）
          3. 再失败 → 无 MLLM 模式（规则兜底）

        从 config 中读取:
          - orchestrator.mllm_model: 模型路径
          - orchestrator.mllm_precision: int4 | int8
          - orchestrator.device: 设备
        """
        orch_cfg = self.config.get("orchestrator", {})
        model_path = orch_cfg.get("mllm_model", "")
        local_files_only = orch_cfg.get("mllm_local_files_only", True)

        if not model_path:
            logger.info("[Agent] No MLLM model configured, using rule-based mode")
            return

        path = Path(str(model_path))
        if local_files_only and not path.exists():
            alternative = Path("models") / path.name
            if alternative.exists():
                self.config.setdefault("orchestrator", {})[
                    "mllm_model"
                ] = str(alternative.resolve())
            else:
                logger.warning(
                    "[Agent] Local MLLM not found at '%s' or '%s'; "
                    "using rule-based mode",
                    path,
                    alternative,
                )
                return

        try:
            runtime = get_shared_mllm_runtime(self.config)
            runtime.load()
        except (ImportError, MLLMRuntimeError, OSError) as error:
            logger.warning(
                "[Agent] Shared MLLM unavailable: %s. "
                "Agent will use rule-based fallback.",
                error,
            )
            return

        self.mllm_runtime = runtime
        self._mllm_available = True
        logger.info(
            "[Agent] Shared MLLM loaded successfully (%s)",
            runtime.loaded_precision,
        )

    # ═══════════════════════════════════════════════
    # 主处理流程
    # ═══════════════════════════════════════════════

    def process(
        self,
        user_query: str,
        images: Optional[Dict[str, Any]] = None,
        response_language: str = "auto",
    ) -> str:
        """
        主处理流程。

        Args:
            user_query: 用户自然语言查询
            images: 图像字典 {'image_t1': path, ...} 或 {'image': path}

        Returns:
            自然语言回复
        """
        return self.process_detailed(
            user_query,
            images,
            response_language=response_language,
        ).response

    def process_detailed(
        self,
        user_query: str,
        images: Optional[Dict[str, Any]] = None,
        observer: Optional[ExecutionObserver] = None,
        cancellation: Optional[CancellationToken] = None,
        resume_results: Optional[Mapping[str, Dict[str, Any]]] = None,
        response_language: str = "auto",
    ) -> ProcessResult:
        """Process a query and return the plan, execution report, and response."""
        resolved_language = self._resolve_response_language(
            user_query,
            response_language,
        )
        intent = self._parse_intent(user_query)
        self._apply_response_language(intent, resolved_language)

        try:
            plan = self._decompose_task(intent, images or {})
        except PlanValidationError as error:
            logger.warning(
                "[Agent] Invalid MLLM plan: %s. Falling back to rules.",
                error,
            )
            fallback_intent = self._rule_based_parse(user_query)
            self._apply_response_language(
                fallback_intent,
                resolved_language,
            )
            try:
                plan = self._decompose_task(fallback_intent, images or {})
                intent = fallback_intent
            except PlanValidationError as fallback_error:
                logger.error("[Agent] Invalid fallback plan: %s", fallback_error)
                context = ExecutionContext(plan=[])
                self.last_execution_context = context
                response = f"任务规划失败：{fallback_error}"
                return ProcessResult(
                    query=user_query,
                    intent=fallback_intent,
                    plan=[],
                    context=context,
                    response=response,
                )

        if not plan and intent.get("query_type") == "chat":
            context = ExecutionContext(plan=[])
            self.last_execution_context = context
            response = self._generate_chat_response(
                user_query,
                resolved_language,
            )
            return ProcessResult(
                query=user_query,
                intent=intent,
                plan=[],
                context=context,
                response=response,
            )

        context = self.execute_plan(
            plan,
            observer=observer,
            cancellation=cancellation,
            resume_results=resume_results,
        )
        response = self._generate_response(
            user_query,
            context.steps,
            resolved_language,
        )
        return ProcessResult(
            query=user_query,
            intent=intent,
            plan=plan,
            context=context,
            response=response,
        )

    # ═══════════════════════════════════════════════
    # 意图解析
    # ═══════════════════════════════════════════════

    def _parse_intent(self, query: str) -> Dict[str, Any]:
        """
        解析用户意图。

        双路径:
          - MLLM 可用 → 构建 Prompt → 调用 MLLM → 提取 JSON
          - MLLM 不可用 → 规则关键词匹配

        Args:
            query: 用户自然语言查询

        Returns:
            意图字典:
            {
                "tasks": [
                    {
                        "tool": "change_detection",
                        "inputs": {"image_t1": "<from_user>", ...},
                        "depends_on": [],
                        "label": "检测变化区域"
                    },
                    ...
                ],
                "query_type": "simple" | "composite" | "chat",
                "original_language": "zh" | "en"
            }
        """
        logger.info(f"[Agent] Parsing intent: '{query[:80]}...'")

        if self._is_non_visual_chat_query(query):
            return {
                "tasks": [],
                "query_type": "chat",
                "original_language": self._detect_language(query),
                "query": query,
            }

        if self._mllm_available:
            try:
                intent = self._mllm_parse_intent(query)
                if intent.get("tasks"):
                    return intent
                logger.warning(
                    "[Agent] MLLM produced no valid visual task, "
                    "falling back to rules"
                )
            except Exception as e:
                logger.warning(f"[Agent] MLLM intent parsing failed: {e}, falling back to rules")

        # 规则兜底
        return self._rule_based_parse(query)

    def _mllm_parse_intent(self, query: str) -> Dict[str, Any]:
        """使用 MLLM 解析意图。"""
        # 构建工具列表
        tool_list = self._build_tool_list_text()

        # 构建 Prompt
        prompt = INTENT_PARSING_PROMPT.format(
            tool_list=tool_list,
            user_query=query,
        )

        # 调用 MLLM（纯文本模式，不需要图像）
        messages = [
            {
                "role": "system",
                "content": (
                    self.get_system_prompt()
                    + "\n仅输出符合要求的 JSON，不要输出解释。"
                ),
            },
            {"role": "user", "content": prompt},
        ]
        raw_output = self._call_mllm_text(messages)

        # 提取 JSON
        intent = self._extract_json(raw_output, default={"tasks": [], "query_type": "simple", "original_language": "zh"})

        # 确保必要字段存在
        intent.setdefault("tasks", [])
        intent.setdefault("query_type", "simple")
        intent.setdefault("original_language", "zh")

        # 验证 tasks
        available = set(self.registry.list_tools().keys())
        valid_tasks = []
        for task in intent.get("tasks", []):
            tool = task.get("tool", "")
            if tool in available:
                task.setdefault("depends_on", [])
                task.setdefault("label", tool)
                task.setdefault("inputs", {})
                valid_tasks.append(task)
            else:
                logger.warning(f"[Agent] Unknown tool '{tool}' from MLLM output, skipping")

        intent["tasks"] = valid_tasks

        logger.info(f"[Agent] MLLM intent: {len(valid_tasks)} task(s)")
        return intent

    def _rule_based_parse(self, query: str) -> Dict[str, Any]:
        """
        基于规则的意图解析（MLLM 不可用时的兜底方案）。

        支持:
          1. 复合模式匹配（多工具联动）
          2. 精确关键词匹配（RULE_PATTERNS）
          3. 复合词匹配（MULTI_WORD_MATCH: 多个词同时出现）
        """
        query_lower = query.lower()
        language = self._detect_language(query)

        if self._is_complex_spatial_count_query(query):
            logger.warning(
                "[Agent] Rule fallback cannot safely resolve a reference-aware "
                "spatial count query"
            )
            return {
                "tasks": [],
                "query_type": "chat",
                "original_language": language,
                "query": query,
                "unsupported_reason": "complex_spatial_counting",
            }

        # 1. 检查复合模式
        for keywords, tools, _ in COMPOSITE_PATTERNS:
            if self._matches_patterns(query_lower, keywords):
                tasks = []
                for tool in tools:
                    tasks.append({
                        "tool": tool,
                        "inputs": self._default_inputs_for_tool(tool, query),
                        "depends_on": [],
                        "label": tool,
                    })
                logger.info(f"[Agent] Rule-based composite intent: {[t['tool'] for t in tasks]}")
                return {
                    "tasks": tasks,
                    "query_type": "composite",
                    "original_language": language,
                }

        # 2. 精确关键词匹配
        for keywords, tool, _ in RULE_PATTERNS:
            if self._matches_patterns(query_lower, keywords):
                tasks = [{
                    "tool": tool,
                    "inputs": self._default_inputs_for_tool(tool, query),
                    "depends_on": [],
                    "label": tool,
                }]
                logger.info(f"[Agent] Rule-based intent: [{tool}]")
                return {
                    "tasks": tasks,
                    "query_type": "simple",
                    "original_language": language,
                }

        # 3. 复合词匹配（多个独立词同时出现）
        for tool_name, word_pairs in MULTI_WORD_MATCH.items():
            for w1, w2 in word_pairs:
                if w1 in query_lower and w2 in query_lower:
                    tasks = [{
                        "tool": tool_name,
                        "inputs": self._default_inputs_for_tool(tool_name, query),
                        "depends_on": [],
                        "label": tool_name,
                    }]
                    logger.info(
                        f"[Agent] Rule-based intent (multi-word): [{tool_name}] "
                        f"matched '{w1}' + '{w2}'"
                    )
                    return {
                        "tasks": tasks,
                        "query_type": "simple",
                        "original_language": language,
                    }

        # 4. 无匹配
        logger.warning(f"[Agent] No rule matched for query: '{query[:50]}...'")
        return {
            "tasks": [],
            "query_type": "chat",
            "original_language": language,
            "query": query,
        }

    @staticmethod
    def _is_non_visual_chat_query(query: str) -> bool:
        """Return whether the query asks about system/help rather than images."""
        normalized = query.strip().lower()
        if not normalized:
            return False
        patterns = [
            r"^(介绍|说明|讲讲|说说).*(能力|功能|系统|你自己|自己)",
            r"^(你|系统).*(能做什么|有什么能力|有哪些功能|可以做什么)",
            r"(使用帮助|帮助|help|usage|capabilities|what can you do)",
            r"(介绍一下.*项目|介绍.*星瀚智算|介绍.*starvision)",
        ]
        return any(
            re.search(pattern, normalized, flags=re.IGNORECASE)
            for pattern in patterns
        )

    @staticmethod
    def _matches_patterns(query: str, patterns: List[str]) -> bool:
        """将规则项作为正则表达式匹配，同时兼容普通关键词。"""
        for pattern in patterns:
            try:
                if re.search(pattern, query, flags=re.IGNORECASE):
                    return True
            except re.error:
                if pattern in query:
                    return True
        return False

    @staticmethod
    def _detect_language(query: str) -> str:
        """Infer the primary script from CJK characters and Latin words."""
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", query))
        latin_word_count = len(re.findall(r"[A-Za-z]+", query))
        return "zh" if cjk_count and cjk_count >= latin_word_count else "en"

    def _resolve_response_language(
        self,
        query: str,
        requested: str,
    ) -> str:
        """Resolve the API's explicit language or infer it from the query."""
        if requested == "auto":
            return self._detect_language(query)
        if requested not in {"zh", "en"}:
            raise ValueError("response_language must be one of: auto, zh, en")
        return requested

    def _apply_response_language(
        self,
        intent: Dict[str, Any],
        language: str,
    ) -> None:
        """Propagate one resolved language to every language-aware task."""
        intent["original_language"] = language
        for task in intent.get("tasks", []):
            if not isinstance(task, dict):
                continue
            tool = self.registry.describe(str(task.get("tool", "")))
            properties = (
                tool.input_schema.get("properties", {})
                if tool is not None
                else {}
            )
            if "language" not in properties:
                continue
            inputs = task.setdefault("inputs", {})
            if isinstance(inputs, dict):
                inputs["language"] = language

    @staticmethod
    def _is_complex_spatial_count_query(query: str) -> bool:
        """Keep rule fallback from inventing reference-aware count semantics."""
        asks_for_count = re.search(
            r"\bhow\s+many\b|多少|几(?:个|艘|辆|架|栋|座|处|只|条)",
            query,
            flags=re.IGNORECASE,
        ) is not None
        return asks_for_count and contains_complex_spatial_relation(query)

    def _default_inputs_for_tool(
        self, tool_name: str, query: str = ""
    ) -> Dict[str, Any]:
        """根据工具 Schema 和原始查询生成规则路径输入。"""
        tool = self.registry.describe(tool_name)
        if tool is None:
            return {}

        schema = tool.input_schema
        inputs = {}
        image_fields = {"image", "image_t1", "image_t2"}

        # 只有图像字段来自 images 参数，文本业务字段不能映射成图像路径。
        for field in schema.get("required", []):
            if field in image_fields:
                inputs[field] = "<from_user>"

        if tool_name == "visual_qa":
            inputs["question"] = query
            inputs["language"] = self._detect_language(query)
        elif tool_name == "visual_grounding":
            inputs["referring_expression"] = query
        elif tool_name == "object_counting":
            inputs["object_type"] = extract_object_type(query)
            color = self._extract_color(query)
            if (
                color is not None
                and "attribute_filters" in schema.get("properties", {})
            ):
                inputs["attribute_filters"] = {"color": color}
            region_bbox = extract_coarse_region_bbox(query)
            if (
                region_bbox is not None
                and "region_bbox" in schema.get("properties", {})
            ):
                inputs["region_bbox"] = region_bbox
                inputs["counting_mode"] = "regional"

        return inputs

    @staticmethod
    def _extract_color(query: str) -> str | None:
        """Extract one supported color constraint from a counting query."""
        return extract_color(query)

    # ═══════════════════════════════════════════════
    # 任务分解
    # ═══════════════════════════════════════════════

    def _decompose_task(self, intent: Dict, images: Dict) -> List[TaskPlan]:
        """
        将意图分解为具体工具调用计划。

        处理:
          1. 将 intent["tasks"] 中的每个 task 转为 TaskPlan
          2. 解析 inputs 中的特殊值:
             - "<from_user>" → 根据 input_schema 映射 images 中的对应键
          3. 验证 tool 在 registry 中存在
          4. 对 depends_on 做合法性检查

        Args:
            intent: _parse_intent 的输出
            images: 用户提供的图像字典 {key: path}

        Returns:
            有序的 TaskPlan 列表（含依赖关系）
        """
        plans: List[TaskPlan] = []
        available = set(self.registry.list_tools().keys())
        raw_tasks = [
            task for task in intent.get("tasks", [])
            if isinstance(task, dict)
        ]
        tool_counts: Dict[str, int] = defaultdict(int)
        raw_dependencies: Dict[str, List[str]] = {}

        for task in raw_tasks:
            tool_name = task.get("tool", "")

            # 验证工具存在
            if tool_name not in available:
                logger.warning(
                    f"[Agent] Skipping unknown tool '{tool_name}'. "
                    f"Available: {list(available)}"
                )
                continue

            tool_counts[tool_name] += 1
            task_id = task.get("task_id") or (
                f"{tool_name}_{tool_counts[tool_name]}"
            )
            self._validate_task_id(task_id)

            # 解析输入参数
            inputs = self._resolve_inputs(task.get("inputs", {}), images, tool_name)
            missing_images = self._missing_required_images(tool_name, inputs)
            if missing_images:
                raise PlanValidationError(
                    "Task requires image input but no image was provided: "
                    f"{tool_name} missing {', '.join(missing_images)}"
                )

            raw_bindings = task.get("input_bindings", {})
            if not isinstance(raw_bindings, dict):
                raise PlanValidationError(
                    f"Task '{task_id}' input_bindings must be an object"
                )
            bindings = {
                field_name: ResultBinding.from_value(binding)
                for field_name, binding in raw_bindings.items()
            }

            dependencies = task.get("depends_on", [])
            if not isinstance(dependencies, list) or not all(
                isinstance(dependency, str) for dependency in dependencies
            ):
                raise PlanValidationError(
                    f"Task '{task_id}' depends_on must be a string array"
                )

            plan = TaskPlan(
                tool_name=tool_name,
                inputs=inputs,
                depends_on=[],
                label=task.get("label", tool_name),
                task_id=task_id,
                input_bindings=bindings,
            )
            plans.append(plan)
            raw_dependencies[task_id] = dependencies

        self._resolve_dependency_references(plans, raw_dependencies)
        plans = self._topological_sort(plans)

        logger.info(
            f"[Agent] Task plan: {' → '.join(p.tool_name for p in plans) if plans else 'empty'}"
        )
        return plans

    @staticmethod
    def _validate_task_id(task_id: Any) -> None:
        """Validate the stable identifier used by dependencies and results."""
        if not isinstance(task_id, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_-]*", task_id
        ):
            raise PlanValidationError(
                f"Invalid task_id '{task_id}'. Use letters, numbers, '_' or '-' "
                "and start with a letter."
            )

    def _resolve_dependency_references(
        self,
        plans: List[TaskPlan],
        raw_dependencies: Dict[str, List[str]],
    ) -> None:
        """Resolve task IDs and unambiguous legacy tool-name dependencies."""
        task_ids = {plan.task_id for plan in plans}
        if len(task_ids) != len(plans):
            raise PlanValidationError("Task IDs must be unique within one plan")

        tool_to_task_ids: Dict[str, List[str]] = defaultdict(list)
        for plan in plans:
            tool_to_task_ids[plan.tool_name].append(plan.task_id)

        for plan in plans:
            resolved: List[str] = []
            for dependency in raw_dependencies.get(plan.task_id, []):
                if dependency in task_ids:
                    resolved.append(dependency)
                    continue

                candidates = tool_to_task_ids.get(dependency, [])
                if len(candidates) == 1:
                    resolved.append(candidates[0])
                    continue
                if len(candidates) > 1:
                    raise PlanValidationError(
                        f"Dependency '{dependency}' for task '{plan.task_id}' "
                        "is ambiguous; reference a task_id instead"
                    )
                raise PlanValidationError(
                    f"Dependency '{dependency}' for task '{plan.task_id}' "
                    "does not exist"
                )

            plan.depends_on = list(dict.fromkeys(resolved))
            normalized_bindings: Dict[str, ResultBinding] = {}
            for field_name, binding in plan.input_bindings.items():
                source_task_id = self._resolve_task_reference(
                    binding.source_task_id,
                    task_ids,
                    tool_to_task_ids,
                    plan.task_id,
                )
                normalized_binding = ResultBinding(
                    source_task_id=source_task_id,
                    source_path=binding.source_path,
                )
                normalized_bindings[field_name] = normalized_binding
                if source_task_id not in task_ids:
                    raise PlanValidationError(
                        f"Binding source '{source_task_id}' for task "
                        f"'{plan.task_id}' does not exist"
                    )
                if source_task_id not in plan.depends_on:
                    plan.depends_on.append(source_task_id)
            plan.input_bindings = normalized_bindings

    @staticmethod
    def _resolve_task_reference(
        reference: str,
        task_ids: set,
        tool_to_task_ids: Dict[str, List[str]],
        owner_task_id: str,
    ) -> str:
        """Resolve an exact task ID or an unambiguous legacy tool name."""
        if reference in task_ids:
            return reference
        candidates = tool_to_task_ids.get(reference, [])
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise PlanValidationError(
                f"Reference '{reference}' for task '{owner_task_id}' is "
                "ambiguous; use task_id"
            )
        raise PlanValidationError(
            f"Reference '{reference}' for task '{owner_task_id}' does not exist"
        )

    def _resolve_inputs(
        self, raw_inputs: Dict[str, Any], images: Dict[str, Any], tool_name: str
    ) -> Dict[str, Any]:
        """
        解析输入参数中的特殊占位符。

        支持:
          - "<from_user>" → 从 images 字典智能匹配
          - 普通值 → 原样保留

        Args:
            raw_inputs: MLLM/规则输出的原始 inputs
            images: 用户提供的图像字典
            tool_name: 工具名（用于 schema 查找）

        Returns:
            解析后的 inputs
        """
        resolved = {}
        tool = self.registry.describe(tool_name)
        schema = tool.input_schema if tool else {}
        image_fields = {"image", "image_t1", "image_t2"}

        for key, value in raw_inputs.items():
            if value == "<from_user>" and key in image_fields:
                # 尝试智能映射
                resolved[key] = self._map_image_key(key, images)
            else:
                resolved[key] = value

        # 对于有 image_t1/image_t2 但 images 只提供了单张图的情况
        # 尝试用同一张图填充
        required = schema.get("required", [])
        for field in required:
            if field not in resolved and field in ("image_t1", "image_t2", "image"):
                resolved[field] = self._map_image_key(field, images)

        return resolved

    def _missing_required_images(
        self,
        tool_name: str,
        resolved_inputs: Dict[str, Any],
    ) -> List[str]:
        """Return required image fields that are still empty after mapping."""
        tool = self.registry.describe(tool_name)
        if tool is None:
            return []
        schema = tool.input_schema
        required = schema.get("required", [])
        image_fields = {"image", "image_t1", "image_t2"}
        missing = []
        for field in required:
            if field not in image_fields:
                continue
            value = resolved_inputs.get(field)
            if not isinstance(value, str) or not value.strip():
                missing.append(field)
        return missing

    def _map_image_key(self, key: str, images: Dict[str, Any]) -> str:
        """将 schema 字段名映射到用户提供的图像路径。"""
        # 直接匹配
        if key in images:
            return images[key]

        aliases = {
            "image_t1": ("before", "earlier", "old", "t1", "first"),
            "image_t2": ("after", "later", "new", "t2", "second"),
            "image": ("image", "img", "path"),
        }
        for alias in aliases.get(key, ()):
            value = images.get(alias)
            if isinstance(value, str):
                return value

        image_values = [value for value in images.values() if isinstance(value, str)]
        if key == "image_t2" and len(image_values) >= 2:
            return image_values[1]
        if image_values:
            return image_values[0]

        return ""

    def _topological_sort(self, plans: List[TaskPlan]) -> List[TaskPlan]:
        """
        对 TaskPlan 列表做拓扑排序。

        确保: 如果 B 依赖 A，则 A 在 B 之前。
        无依赖关系的任务保持原有顺序。
        """
        if not plans:
            return plans

        self._assign_missing_task_ids(plans)
        task_to_plan = {plan.task_id: plan for plan in plans}
        if len(task_to_plan) != len(plans):
            raise PlanValidationError("Task IDs must be unique within one plan")

        self._resolve_legacy_plan_dependencies(plans)
        in_degree: Dict[str, int] = {plan.task_id: 0 for plan in plans}
        adjacency: Dict[str, List[str]] = {
            plan.task_id: [] for plan in plans
        }

        for plan in plans:
            if plan.task_id in plan.depends_on:
                raise PlanValidationError(
                    f"Task '{plan.task_id}' cannot depend on itself"
                )
            for dependency in plan.depends_on:
                if dependency not in adjacency:
                    raise PlanValidationError(
                        f"Task '{plan.task_id}' depends on unknown task "
                        f"'{dependency}'"
                    )
                adjacency[dependency].append(plan.task_id)
                in_degree[plan.task_id] += 1

        # Kahn 算法
        queue = [
            plan.task_id for plan in plans
            if in_degree[plan.task_id] == 0
        ]
        sorted_task_ids: List[str] = []

        while queue:
            task_id = queue.pop(0)
            sorted_task_ids.append(task_id)
            for neighbor in adjacency[task_id]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(sorted_task_ids) != len(plans):
            cyclic = [
                task_id for task_id, degree in in_degree.items()
                if degree > 0
            ]
            raise PlanValidationError(
                "Task plan contains a dependency cycle involving: "
                + ", ".join(cyclic)
            )

        return [task_to_plan[task_id] for task_id in sorted_task_ids]

    def _assign_missing_task_ids(self, plans: List[TaskPlan]) -> None:
        """Assign deterministic IDs to plans created through the Python API."""
        counts: Dict[str, int] = defaultdict(int)
        used = {plan.task_id for plan in plans if plan.task_id}
        for plan in plans:
            if plan.task_id:
                self._validate_task_id(plan.task_id)
                continue
            counts[plan.tool_name] += 1
            candidate = f"{plan.tool_name}_{counts[plan.tool_name]}"
            while candidate in used:
                counts[plan.tool_name] += 1
                candidate = f"{plan.tool_name}_{counts[plan.tool_name]}"
            plan.task_id = candidate
            used.add(candidate)

    def _resolve_legacy_plan_dependencies(
        self, plans: List[TaskPlan]
    ) -> None:
        """Resolve tool-name dependencies for callers using the old API."""
        task_ids = {plan.task_id for plan in plans}
        tool_to_task_ids: Dict[str, List[str]] = defaultdict(list)
        for plan in plans:
            tool_to_task_ids[plan.tool_name].append(plan.task_id)

        for plan in plans:
            resolved: List[str] = []
            for dependency in plan.depends_on:
                if dependency in task_ids:
                    resolved.append(dependency)
                    continue
                candidates = tool_to_task_ids.get(dependency, [])
                if len(candidates) == 1:
                    resolved.append(candidates[0])
                    continue
                if len(candidates) > 1:
                    raise PlanValidationError(
                        f"Dependency '{dependency}' is ambiguous; use task_id"
                    )
                raise PlanValidationError(
                    f"Unknown dependency '{dependency}'"
                )
            plan.depends_on = list(dict.fromkeys(resolved))

            normalized_bindings: Dict[str, ResultBinding] = {}
            for field_name, raw_binding in plan.input_bindings.items():
                binding = ResultBinding.from_value(raw_binding)
                source_task_id = self._resolve_task_reference(
                    binding.source_task_id,
                    task_ids,
                    tool_to_task_ids,
                    plan.task_id,
                )
                normalized_bindings[field_name] = ResultBinding(
                    source_task_id,
                    binding.source_path,
                )
                if source_task_id not in plan.depends_on:
                    plan.depends_on.append(source_task_id)
            plan.input_bindings = normalized_bindings

    # ═══════════════════════════════════════════════
    # 执行计划
    # ═══════════════════════════════════════════════

    def _execute_plan(self, plan: List[TaskPlan]) -> List[ExecutionStep]:
        """
        Execute a plan and return its steps for backward compatibility.

        New callers should prefer :meth:`execute_plan`, which also returns the
        isolated execution context.
        """
        return self.execute_plan(plan).steps

    def execute_plan(
        self,
        plan: List[TaskPlan],
        observer: Optional[ExecutionObserver] = None,
        cancellation: Optional[CancellationToken] = None,
        resume_results: Optional[Mapping[str, Dict[str, Any]]] = None,
    ) -> ExecutionContext:
        """
        Execute tasks in dependency order.

        Dependencies control ordering and failure propagation. Previous results
        remain in ``ExecutionContext`` and enter module inputs only through an
        explicit binding to a field declared by that module's input Schema.

        Args:
            plan: 有序的 TaskPlan 列表

        Returns:
            Complete execution context.
        """
        sorted_plan = self._topological_sort(plan)
        active_observer = observer or NullExecutionObserver()
        active_cancellation = cancellation or NeverCancelled()
        context = ExecutionContext(plan=sorted_plan)
        self.last_execution_context = context
        active_observer.on_plan_created(sorted_plan)
        reusable = dict(resume_results or {})

        for task in sorted_plan:
            active_cancellation.raise_if_cancelled()
            reused_result = reusable.get(task.task_id)
            if reused_result is not None:
                reused = ExecutionStep(
                    plan=task,
                    status="success",
                    result=reused_result,
                    duration_ms=0.0,
                )
                context.record(reused)
                on_reused = getattr(
                    active_observer,
                    "on_step_reused",
                    active_observer.on_step_finished,
                )
                on_reused(reused)
                continue
            # 检查依赖是否满足
            unsatisfied = [
                dependency for dependency in task.depends_on
                if not context.is_successful(dependency)
            ]
            if unsatisfied:
                error = (
                    "Dependencies not satisfied: " + ", ".join(unsatisfied)
                )
                logger.error(
                    "[Agent] %s for task '%s'", error, task.task_id
                )
                skipped = ExecutionStep(
                    plan=task,
                    status="skipped",
                    error=error,
                    error_type="DependencyError",
                )
                context.record(skipped)
                active_observer.on_step_finished(skipped)
                continue

            start = time.time()
            active_observer.on_step_started(task)
            try:
                inputs = self._resolve_input_bindings(task, context)
                self.loader.ensure_loaded(task.tool_name)
                result = self.registry.call(task.tool_name, inputs)
                active_cancellation.raise_if_cancelled()
                duration = round((time.time() - start) * 1000, 2)

                result_status = result.get("status", "error")
                step = ExecutionStep(
                    plan=task,
                    status="success" if result_status == "success" else "failed",
                    result=result,
                    error=result.get("error") if result_status != "success" else None,
                    error_type=(
                        result.get("error_type")
                        if result_status != "success"
                        else None
                    ),
                    duration_ms=duration,
                )
            except ExecutionCancelled:
                raise
            except Exception as e:
                duration = round((time.time() - start) * 1000, 2)
                step = ExecutionStep(
                    plan=task,
                    status="failed",
                    error=str(e),
                    error_type=type(e).__name__,
                    duration_ms=duration,
                )
                logger.error(
                    "[Agent] Task '%s' (%s) failed: %s",
                    task.task_id,
                    task.tool_name,
                    e,
                )

            context.record(step)
            active_observer.on_step_finished(step)

        return context

    def _resolve_input_bindings(
        self,
        task: TaskPlan,
        context: ExecutionContext,
    ) -> Dict[str, Any]:
        """Resolve explicit result bindings without adding undeclared fields."""
        inputs = dict(task.inputs)
        if not task.input_bindings:
            return inputs

        module = self.registry.describe(task.tool_name)
        if module is None:
            raise KeyError(f"Tool '{task.tool_name}' is not registered")
        declared_fields = set(
            module.input_schema.get("properties", {}).keys()
        )

        for target_field, binding in task.input_bindings.items():
            if target_field not in declared_fields:
                raise PlanValidationError(
                    f"Task '{task.task_id}' binds undeclared input field "
                    f"'{target_field}' for tool '{task.tool_name}'"
                )
            inputs[target_field] = context.get_output(
                binding.source_task_id,
                binding.source_path,
            )
        return inputs

    # ═══════════════════════════════════════════════
    # 回复生成
    # ═══════════════════════════════════════════════

    def _generate_response(
        self,
        query: str,
        steps: List[ExecutionStep],
        response_language: str = "auto",
    ) -> str:
        """
        整合所有工具结果，生成自然语言回复。

        双路径:
          - MLLM 可用 → 构建回复 Prompt → 调用 MLLM 生成流畅回复
          - MLLM 不可用 → 规则模板拼接

        Args:
            query: 原始用户查询
            steps: 所有执行步骤

        Returns:
            自然语言回复字符串
        """
        if not steps:
            return (
                "未能识别您的查询意图。请尝试更明确地描述您想要执行的操作。\n\n"
                "支持的查询类型：\n"
                "  - 检测遥感图像中的变化区域\n"
                "  - 描述图像中的场景内容\n"
                "  - 回答关于图像的特定问题\n"
                "  - 定位图像中的特定目标\n"
                "  - 统计图像中特定对象的数量"
            )

        if self._mllm_available:
            try:
                return self._mllm_generate_response(
                    query,
                    steps,
                    response_language,
                )
            except Exception as e:
                logger.warning(f"[Agent] MLLM response generation failed: {e}, falling back to rules")

        return self._rule_based_response(
            query,
            steps,
            response_language,
        )

    def _generate_chat_response(
        self,
        query: str,
        response_language: str = "auto",
    ) -> str:
        """Return a deterministic capability/help response without tools."""
        language = self._resolve_response_language(
            query,
            response_language,
        )
        if language == "en":
            return (
                "I am the StarVision orchestration center. I can dispatch "
                "remote-sensing modules for change detection, change "
                "captioning, image captioning, visual question answering, "
                "visual grounding, object counting, scene classification, "
                "and semantic segmentation. Please provide the "
                "required image path or image pair when you want to run an "
                "analysis task."
            )
        return (
            "我是「星瀚智算」调度中心，可以按需调用遥感解译模块完成："
            "变化检测、变化描述、图像描述、视觉问答、视觉定位、目标计数、"
            "场景分类和语义分割。"
            "如果要执行具体分析，请同时提供所需的图像路径或双时相图像。"
        )

    def _mllm_generate_response(
        self,
        query: str,
        steps: List[ExecutionStep],
        response_language: str = "auto",
    ) -> str:
        """使用 MLLM 生成自然语言回复。"""
        # 构建执行结果摘要
        results_text = self._format_steps_for_mllm(steps)

        prompt = RESPONSE_GENERATION_PROMPT.format(
            user_query=query,
            execution_results=results_text,
        )
        resolved_language = self._resolve_response_language(
            query,
            response_language,
        )
        language_instruction = (
            "必须使用简体中文回复。"
            if resolved_language == "zh"
            else "You must answer in English."
        )
        prompt = f"{prompt}\n\n{language_instruction}"

        messages = [
            {"role": "system", "content": "You are a helpful remote sensing analysis assistant."},
            {"role": "user", "content": prompt},
        ]
        response = self._call_mllm_text(messages)
        response = response.strip()
        if not response:
            return self._rule_based_response(
                query,
                steps,
                resolved_language,
            )
        if self.mllm_runtime is None:
            raise ValueError(
                "MLLM runtime is unavailable for response localization"
            )
        return localize_generated_text(
            response,
            resolved_language,
            self.mllm_runtime.handle(),
        )

    def _rule_based_response(
        self,
        query: str,
        steps: List[ExecutionStep],
        response_language: str = "auto",
    ) -> str:
        """
        基于规则的回复生成（MLLM 不可用时的兜底方案）。

        将各步骤结果格式化为结构化中文文本。
        """
        success_steps = [s for s in steps if s.status == "success"]
        failed_steps = [s for s in steps if s.status != "success"]
        language = self._resolve_response_language(
            query,
            response_language,
        )

        lines = []

        # 成功任务
        if success_steps:
            lines.append(
                (
                    f"[SUCCESS] 共完成 {len(success_steps)} 项任务：\n"
                    if language == "zh"
                    else f"[SUCCESS] Completed {len(success_steps)} task(s):\n"
                )
            )
            for i, step in enumerate(success_steps, 1):
                label = step.plan.label or step.plan.tool_name
                duration = f" ({step.duration_ms}ms)" if step.duration_ms else ""
                lines.append(f"  {i}. [{label}]{duration}")

                if step.result:
                    for key, val in step.result.items():
                        # 跳过元信息字段
                        if key in ("status", "module", "module_version",
                                   "inference_time_ms", "error", "error_type"):
                            continue
                        # 格式化值
                        formatted = self._format_result_value(key, val)
                        lines.append(f"     {key}: {formatted}")

        # 失败任务
        if failed_steps:
            lines.append(
                (
                    f"\n[FAILED] {len(failed_steps)} 项任务失败："
                    if language == "zh"
                    else f"\n[FAILED] {len(failed_steps)} task(s) failed:"
                )
            )
            for step in failed_steps:
                label = step.plan.label or step.plan.tool_name
                error = step.error or (step.result or {}).get("error") or "未知错误"
                lines.append(f"  - [{label}]: {error}")

        if lines:
            return "\n".join(lines)
        return "无任务执行结果。" if language == "zh" else "No task results."

    def _format_result_value(self, key: str, val: Any) -> str:
        """格式化单个结果字段值。"""
        if isinstance(val, str):
            if len(val) > 300:
                return val[:300] + "..."
            return val
        elif isinstance(val, (int, float)):
            if isinstance(val, float):
                return f"{val:.2f}"
            return str(val)
        elif isinstance(val, list):
            if len(val) > 5:
                return f"[{len(val)} items]"
            return str(val)
        elif isinstance(val, dict):
            # 嵌套对象简要展示
            keys = list(val.keys())[:5]
            return "{" + ", ".join(f"{k}: ..." for k in keys) + "}"
        else:
            text = str(val)
            if len(text) > 200:
                text = text[:200] + "..."
            return text

    def _format_steps_for_mllm(self, steps: List[ExecutionStep]) -> str:
        """将执行步骤格式化为 MLLM 可理解的结构化文本。"""
        parts = []
        for i, step in enumerate(steps, 1):
            label = step.plan.label or step.plan.tool_name
            parts.append(f"## 任务{i}: {label}")

            if step.status == "success" and step.result:
                # 提取关键结果
                result = step.result.copy()
                result.pop("status", None)
                result.pop("module", None)
                result.pop("module_version", None)
                result.pop("inference_time_ms", None)
                result.pop("error", None)
                result.pop("error_type", None)
                parts.append(f"状态: 成功 ({step.duration_ms}ms)")
                parts.append(f"结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
            elif step.status in ("failed", "skipped"):
                status_text = "失败" if step.status == "failed" else "跳过"
                parts.append(f"状态: {status_text}")
                parts.append(f"错误: {step.error or '未知错误'}")
            else:
                parts.append(f"状态: {step.status}")

            parts.append("")

        return "\n".join(parts)

    # ═══════════════════════════════════════════════
    # MLLM 调用辅助方法
    # ═══════════════════════════════════════════════

    def _call_mllm_text(self, messages: List[Dict[str, str]]) -> str:
        """
        调用 MLLM 进行纯文本推理。

        Args:
            messages: 消息列表 [{"role": "...", "content": "..."}]

        Returns:
            MLLM 生成的文本
        """
        import torch

        if self.mllm_runtime is None:
            raise MLLMRuntimeError("Shared MLLM runtime is unavailable")

        with self.mllm_runtime.session() as session:
            processor = session.processor
            model = session.model
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = processor(
                text=[text],
                return_tensors="pt",
                padding=True,
            )

            device = next(model.parameters()).device
            inputs = {key: value.to(device) for key, value in inputs.items()}

            orch_cfg = self.config.get("orchestrator", {})
            temperature = orch_cfg.get("temperature", 0.1)
            max_tokens = orch_cfg.get("max_context_length", 8192)
            generation_kwargs = {
                "max_new_tokens": min(max_tokens, 2048),
                "do_sample": temperature > 0,
                "pad_token_id": processor.tokenizer.pad_token_id
                or processor.tokenizer.eos_token_id,
            }
            if temperature > 0:
                generation_kwargs["temperature"] = temperature

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    **generation_kwargs,
                )

            input_len = inputs["input_ids"].shape[1]
            output_ids = generated_ids[0, input_len:]
            response = processor.decode(
                output_ids,
                skip_special_tokens=True,
            )
            return response.strip()

    def _build_tool_list_text(self) -> str:
        """构建 MLLM 可读的工具列表描述。"""
        tools = self.registry.list_tools()
        if not tools:
            return "（暂无可用工具）"

        lines = []
        for name, desc in tools.items():
            tool = self.registry.describe(name)
            if tool is None:
                continue

            schema = tool.input_schema
            required = schema.get("required", [])
            props = schema.get("properties", {})

            # 输入参数简述
            param_parts = []
            for field in required:
                prop = props.get(field, {})
                ptype = prop.get("type", "any")
                pdesc = prop.get("description", "")
                param_parts.append(f"{field} ({ptype}): {pdesc}")
            for field, prop in props.items():
                if field not in required:
                    param_parts.append(f"{field}? ({prop.get('type', 'any')}): {prop.get('description', '')}")

            lines.append(f"  [{name}] {desc}")
            if param_parts:
                lines.append(f"    输入: {'; '.join(param_parts[:5])}")

        return "\n".join(lines)

    def _extract_json(self, text: str, default: Dict[str, Any]) -> Dict[str, Any]:
        """
        从 MLLM 输出中稳健提取 JSON。

        处理常见情况:
          - 纯 JSON
          - JSON 包裹在 ```json ... ``` 代码块中
          - JSON 前后有额外文本
        """
        if not text:
            return default

        # 尝试1: 直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 尝试2: 提取 ```json ... ``` 代码块
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # 尝试3: 提取第一个完整的 JSON 对象
        brace_start = text.find('{')
        if brace_start >= 0:
            depth = 0
            for i in range(brace_start, len(text)):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[brace_start:i + 1])
                        except json.JSONDecodeError:
                            break

        logger.warning(f"[Agent] Failed to extract JSON from MLLM output: {text[:200]}...")
        return default

    # ═══════════════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════════════

    def is_mllm_available(self) -> bool:
        """检查 MLLM 是否可用。"""
        return self._mllm_available

    def _load_system_prompt_template(self) -> str:
        """Load an optional external system prompt with a safe fallback."""
        prompt_path = (
            self.config.get("orchestrator", {}).get("system_prompt_path")
        )
        if not prompt_path:
            return SYSTEM_PROMPT

        path = Path(prompt_path)
        if not path.is_absolute():
            project_root = Path(
                self.config.get("_meta", {}).get(
                    "project_root",
                    Path.cwd(),
                )
            )
            path = project_root / path

        try:
            content = path.read_text(encoding="utf-8").strip()
        except OSError as error:
            logger.warning(
                "[Agent] Cannot read system prompt '%s': %s. "
                "Using built-in prompt.",
                path,
                error,
            )
            return SYSTEM_PROMPT
        return content or SYSTEM_PROMPT

    def get_system_prompt(self) -> str:
        """生成完整的系统 Prompt（含工具描述）。"""
        tool_descriptions = self.registry.get_tool_prompts()
        return (
            self.system_prompt_template
            .replace("{tool_descriptions}", tool_descriptions)
            .replace("{module_list}", tool_descriptions)
        )
