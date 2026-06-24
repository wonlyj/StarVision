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

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path
import json
import re
import logging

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

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════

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

        # ── MLLM 状态 ──
        self.mllm = None
        self.mllm_processor = None  # Qwen2-VL 的图像 processor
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
        precision = orch_cfg.get("mllm_precision", "int4")
        device = self.config.get("system", {}).get("device", "cuda:0")

        if not model_path:
            logger.info("[Agent] No MLLM model configured, using rule-based mode")
            return

        # 解析模型路径：支持 "Qwen/Qwen2-VL-2B-Instruct" 或本地路径
        model_path = Path(model_path)
        if not model_path.exists():
            # 尝试 models/ 前缀
            alt_path = Path("models") / model_path.name
            if alt_path.exists():
                model_path = alt_path
            else:
                logger.warning(
                    f"[Agent] MLLM model not found at '{model_path}' or '{alt_path}', "
                    f"falling back to rule-based mode"
                )
                return

        logger.info(f"[Agent] Loading MLLM from {model_path} ({precision})...")

        try:
            import torch
        except ImportError:
            logger.warning("[Agent] PyTorch is unavailable, using rule-based mode")
            return

        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(
                "[Agent] CUDA was requested but the current PyTorch build has no "
                "CUDA support. Install a CUDA-enabled PyTorch build to enable MLLM."
            )
            return

        attempts = [precision]
        if precision != "int8":
            attempts.append("int8")
        attempts.append(None)

        # 尝试加载
        for attempt, prec in enumerate(attempts):
            try:
                self._try_load_mllm(str(model_path), prec, device)
                self._mllm_available = True
                logger.info(f"[Agent] MLLM loaded successfully ({prec})")
                return
            except Exception as e:
                self.mllm = None
                self.mllm_processor = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if attempt < len(attempts) - 1:
                    logger.warning(
                        f"[Agent] MLLM load failed ({prec}): {e}, trying fallback..."
                    )
                else:
                    logger.warning(
                        f"[Agent] All MLLM load attempts failed. "
                        f"Agent will use rule-based fallback."
                    )

    def _try_load_mllm(self, model_path: str, precision: Optional[str], device: str) -> None:
        """尝试以指定精度加载 MLLM。"""
        import torch
        from transformers import (
            Qwen2VLForConditionalGeneration,
            Qwen2VLProcessor,
        )

        if device.startswith("cuda"):
            device_index = int(device.split(":", 1)[1]) if ":" in device else 0
            device_map: Any = {"": device_index}
            torch_dtype = torch.float16
        else:
            device_map = "cpu"
            torch_dtype = torch.float32

        load_kwargs = {
            "dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": True,
            "local_files_only": Path(model_path).exists(),
        }

        if precision == "int4" and device.startswith("cuda"):
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif precision == "int8" and device.startswith("cuda"):
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )

        # Processor 先加载，避免 processor 配置错误时已经占用大量显存。
        self.mllm_processor = Qwen2VLProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=Path(model_path).exists(),
        )
        self.mllm = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, **load_kwargs
        )

    # ═══════════════════════════════════════════════
    # 主处理流程
    # ═══════════════════════════════════════════════

    def process(self, user_query: str, images: Optional[Dict[str, Any]] = None) -> str:
        """
        主处理流程。

        Args:
            user_query: 用户自然语言查询
            images: 图像字典 {'image_t1': path, ...} 或 {'image': path}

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

        if self._mllm_available:
            try:
                intent = self._mllm_parse_intent(query)
                if intent.get("tasks") or intent.get("query_type") == "chat":
                    return intent
                logger.warning(
                    "[Agent] MLLM produced no valid tasks, falling back to rules"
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
            {"role": "system", "content": "You are a JSON output assistant. Output valid JSON only."},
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
        """根据是否包含中日韩统一表意文字判断查询语言。"""
        return "zh" if re.search(r"[\u4e00-\u9fff]", query) else "en"

    def _default_inputs_for_tool(
        self, tool_name: str, query: str = ""
    ) -> Dict[str, Any]:
        """根据工具 Schema 和原始查询生成规则路径输入。"""
        tool = self.registry.get(tool_name)
        if tool is None:
            return {}

        schema = tool.input_schema
        inputs = {}
        image_fields = {"image", "image_t1", "image_t2"}

        # 只有图像字段来自 images 参数，文本业务字段不能映射成图像路径。
        for field in schema.get("required", []):
            if field in image_fields:
                inputs[field] = "<from_user>"

        # 填充默认值
        for field, prop in schema.get("properties", {}).items():
            if "default" in prop and field not in inputs:
                inputs[field] = prop["default"]

        # 填充全局 config 中的模块默认值
        module_cfg = self.config.get("modules", {}).get(tool_name, {})
        for key, val in module_cfg.items():
            if key in schema.get("properties", {}) and key not in inputs:
                inputs[key] = val

        if tool_name == "visual_qa":
            inputs["question"] = query
            inputs["language"] = self._detect_language(query)
        elif tool_name == "visual_grounding":
            inputs["referring_expression"] = query
        elif tool_name == "object_counting":
            inputs["object_type"] = self._extract_object_type(query)

        return inputs

    @staticmethod
    def _extract_object_type(query: str) -> str:
        """从常见中英文计数查询中提取规范化目标类别。"""
        query_lower = query.lower()
        object_aliases = {
            "ship": ("船", "舰", "ship", "vessel", "boat"),
            "building": ("建筑", "房屋", "楼", "building", "house"),
            "aircraft": ("飞机", "飞行器", "aircraft", "airplane", "plane"),
            "vehicle": ("车辆", "汽车", "卡车", "车", "vehicle", "car", "truck"),
            "harbor": ("港口", "港湾", "码头", "harbor", "port"),
            "oil_tank": ("油罐", "储罐", "oil tank", "storage tank"),
            "bridge": ("桥", "bridge"),
            "road": ("道路", "公路", "road"),
        }
        for object_type, aliases in object_aliases.items():
            if any(alias in query_lower for alias in aliases):
                return object_type
        return "object"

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

        for task in intent.get("tasks", []):
            tool_name = task.get("tool", "")

            # 验证工具存在
            if tool_name not in available:
                logger.warning(
                    f"[Agent] Skipping unknown tool '{tool_name}'. "
                    f"Available: {list(available)}"
                )
                continue

            # 解析输入参数
            inputs = self._resolve_inputs(task.get("inputs", {}), images, tool_name)

            # 验证 depends_on 引用的工具存在
            depends_on = []
            for dep in task.get("depends_on", []):
                if dep in available:
                    depends_on.append(dep)
                else:
                    logger.warning(f"[Agent] Dependency '{dep}' not found, ignoring")

            plan = TaskPlan(
                tool_name=tool_name,
                inputs=inputs,
                depends_on=depends_on,
                label=task.get("label", tool_name),
            )
            plans.append(plan)

        # 拓扑排序：确保依赖的任务排在前面
        plans = self._topological_sort(plans)

        logger.info(
            f"[Agent] Task plan: {' → '.join(p.tool_name for p in plans) if plans else 'empty'}"
        )
        return plans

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
        tool = self.registry.get(tool_name)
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

        name_to_plan = {p.tool_name: p for p in plans}
        in_degree: Dict[str, int] = {p.tool_name: 0 for p in plans}
        adj: Dict[str, List[str]] = {p.tool_name: [] for p in plans}

        for plan in plans:
            for dep in plan.depends_on:
                if dep in adj:
                    adj[dep].append(plan.tool_name)
                    in_degree[plan.tool_name] += 1

        # Kahn 算法
        queue = [name for name, deg in in_degree.items() if deg == 0]
        sorted_names = []

        while queue:
            name = queue.pop(0)
            sorted_names.append(name)
            for neighbor in adj[name]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        # 未排序的（循环依赖或依赖不存在）追加到末尾
        remaining = [name for name in name_to_plan if name not in sorted_names]
        sorted_names.extend(remaining)

        return [name_to_plan[name] for name in sorted_names]

    # ═══════════════════════════════════════════════
    # 执行计划
    # ═══════════════════════════════════════════════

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
            deps_ok = True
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
                    deps_ok = False
                    break

            if not deps_ok:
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

                result_status = result.get("status", "error")
                step = ExecutionStep(
                    plan=task,
                    status="success" if result_status == "success" else "failed",
                    result=result,
                    error=result.get("error") if result_status != "success" else None,
                    duration_ms=duration,
                )
                if result_status == "success":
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

    # ═══════════════════════════════════════════════
    # 回复生成
    # ═══════════════════════════════════════════════

    def _generate_response(self, query: str, steps: List[ExecutionStep]) -> str:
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
                "  • 检测遥感图像中的变化区域\n"
                "  • 描述图像中的场景内容\n"
                "  • 回答关于图像的特定问题\n"
                "  • 定位图像中的特定目标\n"
                "  • 统计图像中特定对象的数量"
            )

        if self._mllm_available:
            try:
                return self._mllm_generate_response(query, steps)
            except Exception as e:
                logger.warning(f"[Agent] MLLM response generation failed: {e}, falling back to rules")

        return self._rule_based_response(query, steps)

    def _mllm_generate_response(self, query: str, steps: List[ExecutionStep]) -> str:
        """使用 MLLM 生成自然语言回复。"""
        # 构建执行结果摘要
        results_text = self._format_steps_for_mllm(steps)

        prompt = RESPONSE_GENERATION_PROMPT.format(
            user_query=query,
            execution_results=results_text,
        )

        messages = [
            {"role": "system", "content": "You are a helpful remote sensing analysis assistant."},
            {"role": "user", "content": prompt},
        ]
        response = self._call_mllm_text(messages)
        return response.strip() or self._rule_based_response(query, steps)

    def _rule_based_response(self, query: str, steps: List[ExecutionStep]) -> str:
        """
        基于规则的回复生成（MLLM 不可用时的兜底方案）。

        将各步骤结果格式化为结构化中文文本。
        """
        success_steps = [s for s in steps if s.status == "success"]
        failed_steps = [s for s in steps if s.status != "success"]

        lines = []

        # 成功任务
        if success_steps:
            lines.append(f"✅ 共完成 {len(success_steps)} 项任务：\n")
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
            lines.append(f"\n❌ {len(failed_steps)} 项任务失败：")
            for step in failed_steps:
                label = step.plan.label or step.plan.tool_name
                error = step.error or (step.result or {}).get("error") or "未知错误"
                lines.append(f"  • [{label}]: {error}")

        return "\n".join(lines) if lines else "无任务执行结果。"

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
            elif step.status == "failed":
                parts.append(f"状态: 失败")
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

        # 使用 processor 构建输入
        text = self.mllm_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.mllm_processor(
            text=[text],
            return_tensors="pt",
            padding=True,
        )

        # 移到模型设备
        device = next(self.mllm.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 推理参数
        orch_cfg = self.config.get("orchestrator", {})
        temperature = orch_cfg.get("temperature", 0.1)
        max_tokens = orch_cfg.get("max_context_length", 8192)

        generation_kwargs = {
            "max_new_tokens": min(max_tokens, 2048),
            "do_sample": temperature > 0,
            "pad_token_id": self.mllm_processor.tokenizer.pad_token_id
            or self.mllm_processor.tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature

        with torch.no_grad():
            generated_ids = self.mllm.generate(**inputs, **generation_kwargs)

        # 解码（只保留生成的部分）
        input_len = inputs["input_ids"].shape[1]
        output_ids = generated_ids[0, input_len:]
        response = self.mllm_processor.decode(output_ids, skip_special_tokens=True)

        return response.strip()

    def _build_tool_list_text(self) -> str:
        """构建 MLLM 可读的工具列表描述。"""
        tools = self.registry.list_tools()
        if not tools:
            return "（暂无可用工具）"

        lines = []
        for name, desc in tools.items():
            tool = self.registry.get(name)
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

    def get_system_prompt(self) -> str:
        """生成完整的系统 Prompt（含工具描述）。"""
        return SYSTEM_PROMPT.format(
            tool_descriptions=self.registry.get_tool_prompts()
        )
