from orchestrator.src.agent import StarVisionAgent, TaskPlan
from orchestrator.src.execution import ExecutionStep
from orchestrator.src.tool_registry import ToolRegistry


class DummyTool:
    description = "dummy tool"
    version = "0.1.0"
    output_schema = {}
    supported_datasets = []
    weight_files = {}

    def __init__(self, module_name, required, result=None):
        self.module_name = module_name
        self.input_schema = {
            "type": "object",
            "required": required,
            "properties": {
                field: {"type": "string"} for field in required
            },
        }
        self.model = None
        self.calls = []
        self.result = result or {
            "status": "success",
            "module": module_name,
            "module_version": self.version,
            "inference_time_ms": 1.0,
        }

    def _load_model(self):
        self.model = object()
        return self.model

    def __call__(self, inputs):
        self.calls.append(inputs)
        return dict(self.result)

    def get_capability_description(self):
        return self.description


def build_agent():
    schemas = {
        "change_detection": ["image_t1", "image_t2"],
        "change_captioning": ["image_t1", "image_t2"],
        "image_captioning": ["image"],
        "visual_qa": ["image", "question"],
        "visual_grounding": ["image", "referring_expression"],
        "object_counting": ["image", "object_type"],
        "scene_classification": ["image"],
        "semantic_segmentation": ["image"],
    }
    registry = ToolRegistry()
    tools = {}
    for name, required in schemas.items():
        tools[name] = DummyTool(name, required)
        if name == "object_counting":
            tools[name].input_schema["properties"]["attribute_filters"] = {
                "type": "object"
            }
            tools[name].input_schema["properties"]["region_bbox"] = {
                "type": "array"
            }
            tools[name].input_schema["properties"]["counting_mode"] = {
                "type": "string"
            }
        if name in {"change_captioning", "image_captioning", "visual_qa"}:
            tools[name].input_schema["properties"]["language"] = {
                "type": "string",
                "enum": ["zh", "en"],
                "default": "zh",
            }
        registry.register(tools[name])
    return StarVisionAgent(registry, config={}), tools


def test_rule_inputs_keep_text_fields_out_of_image_mapping():
    agent, _ = build_agent()

    count_intent = agent._parse_intent("图中有多少艘船？")
    count_inputs = count_intent["tasks"][0]["inputs"]
    assert count_inputs["image"] == "<from_user>"
    assert count_inputs["object_type"] == "ship"

    qa_intent = agent._parse_intent("图中是否有桥？")
    qa_inputs = qa_intent["tasks"][0]["inputs"]
    assert qa_inputs["question"] == "图中是否有桥？"

    grounding_intent = agent._parse_intent("找到左侧的红色油罐车")
    grounding_inputs = grounding_intent["tasks"][0]["inputs"]
    assert grounding_inputs["referring_expression"] == "找到左侧的红色油罐车"

    resolved = agent._resolve_inputs(
        {
            "image": "<from_user>",
            "question": "<from_user>",
        },
        {"image": "scene.png"},
        "visual_qa",
    )
    assert resolved["image"] == "scene.png"
    assert resolved["question"] == "<from_user>"


def test_explicit_response_language_overrides_query_language() -> None:
    agent, tools = build_agent()

    agent.process_detailed(
        "描述这张遥感图像",
        {"image": "scene.png"},
        response_language="en",
    )

    assert tools["image_captioning"].calls[-1]["language"] == "en"


def test_auto_response_language_uses_the_querys_primary_script() -> None:
    agent, _ = build_agent()

    assert agent._resolve_response_language(
        "Describe the 北京 airport image",
        "auto",
    ) == "en"
    assert agent._resolve_response_language(
        "请描述 NDVI 图像",
        "auto",
    ) == "zh"


def test_wrong_language_mllm_summary_falls_back_to_requested_language(
    monkeypatch,
) -> None:
    agent, _ = build_agent()
    agent._mllm_available = True
    monkeypatch.setattr(
        agent,
        "_call_mllm_text",
        lambda messages: "This response ignored the language request.",
    )
    steps = [
        ExecutionStep(
            plan=TaskPlan(
                "image_captioning",
                {},
                task_id="caption",
            ),
            status="success",
            result={"caption": "一幅遥感图像。"},
        )
    ]

    response = agent._generate_response(
        "请描述图像",
        steps,
        response_language="zh",
    )

    assert "This response" not in response
    assert "完成 1 项任务" in response


def test_rule_counting_extracts_color_attribute() -> None:
    agent, _ = build_agent()

    intent = agent._parse_intent("How many red cars are in the image?")

    assert intent["tasks"][0]["tool"] == "object_counting"
    assert intent["tasks"][0]["inputs"]["object_type"] == "vehicle"
    assert intent["tasks"][0]["inputs"]["attribute_filters"] == {
        "color": "red"
    }


def test_rule_counting_extracts_coarse_region_bbox() -> None:
    agent, _ = build_agent()

    intent = agent._parse_intent(
        "How many red cars are in the bottom right area?"
    )

    inputs = intent["tasks"][0]["inputs"]
    assert inputs["counting_mode"] == "regional"
    assert inputs["region_bbox"] == [0.5, 0.5, 1.0, 1.0]


def test_rule_counting_rejects_unsupported_reference_relation() -> None:
    agent, _ = build_agent()

    for query in (
        "How many red cars are below the white building in the bottom right area?",
        "How many red cars are on the lower right side of the road?",
    ):
        intent = agent._parse_intent(query)

        assert intent["tasks"] == []
        assert intent["query_type"] == "chat"
        assert intent["unsupported_reason"] == "complex_spatial_counting"


def test_composite_rules_use_regex():
    agent, _ = build_agent()
    for query in (
        "检测这两张图像的变化并描述变化内容",
        "请检测并描述这两张图之间的变化",
    ):
        intent = agent._parse_intent(query)
        assert [task["tool"] for task in intent["tasks"]] == [
            "change_detection",
            "change_captioning",
        ]
        assert intent["query_type"] == "composite"


def test_change_description_does_not_route_to_detection():
    agent, _ = build_agent()

    intent = agent._parse_intent(
        "描述这两张遥感图像发生了什么变化"
    )

    assert [task["tool"] for task in intent["tasks"]] == [
        "change_captioning"
    ]


def test_counting_has_priority_over_generic_visual_qa():
    agent, _ = build_agent()
    cases = {
        "图中有几艘船？": "zh",
        "How many ships are there?": "en",
    }
    for query, language in cases.items():
        intent = agent._parse_intent(query)
        assert intent["tasks"][0]["tool"] == "object_counting"
        assert intent["original_language"] == language


def test_new_remote_sensing_tasks_route_before_generic_qa_and_captioning():
    agent, _ = build_agent()
    cases = {
        "请判断这张遥感图像是什么场景": "scene_classification",
        "Classify the scene in this image": "scene_classification",
        "请对这张图进行逐像素地物分类": "semantic_segmentation",
        "Run semantic segmentation on the image": "semantic_segmentation",
    }
    for query, expected in cases.items():
        intent = agent._parse_intent(query)
        assert intent["tasks"][0]["tool"] == expected


def test_chinese_presence_question_routes_to_visual_qa():
    agent, _ = build_agent()
    for query in (
        "图中有飞机吗？",
        "这张图有没有机场？",
        "图像中是否存在桥梁？",
    ):
        intent = agent._parse_intent(query)
        task = intent["tasks"][0]
        assert task["tool"] == "visual_qa"
        assert task["inputs"]["question"] == query
        assert intent["original_language"] == "zh"


def test_empty_mllm_plan_falls_back_to_rules(monkeypatch):
    agent, _ = build_agent()
    agent._mllm_available = True
    monkeypatch.setattr(
        agent,
        "_mllm_parse_intent",
        lambda query: {
            "tasks": [],
            "query_type": "simple",
            "original_language": "zh",
        },
    )

    intent = agent._parse_intent("图中有多少艘船？")
    assert intent["tasks"][0]["tool"] == "object_counting"


def test_empty_mllm_chat_plan_for_visual_query_falls_back_to_rules(monkeypatch):
    agent, _ = build_agent()
    agent._mllm_available = True
    monkeypatch.setattr(
        agent,
        "_mllm_parse_intent",
        lambda query: {
            "tasks": [],
            "query_type": "chat",
            "original_language": "en",
        },
    )

    intent = agent._parse_intent("Does the image contain any other objects?")

    assert intent["tasks"][0]["tool"] == "visual_qa"


def test_invalid_mllm_plan_falls_back_to_a_valid_rule_plan(monkeypatch):
    agent, _ = build_agent()
    agent._mllm_available = True
    monkeypatch.setattr(
        agent,
        "_mllm_parse_intent",
        lambda query: {
            "tasks": [{
                "task_id": "detect_changes",
                "tool": "change_detection",
                "inputs": {
                    "image_t1": "<from_user>",
                    "image_t2": "<from_user>",
                },
                "depends_on": ["detect_changes"],
            }],
            "query_type": "simple",
            "original_language": "en",
        },
    )

    result = agent.process_detailed(
        "Does the image contain any other visible objects?",
        {"image": "scene.png"},
    )

    assert [plan.tool_name for plan in result.plan] == ["visual_qa"]


def test_capability_chat_does_not_call_modules_even_when_mllm_available(monkeypatch):
    agent, tools = build_agent()
    agent._mllm_available = True

    def bad_mllm_plan(query):
        return {
            "tasks": [{
                "tool": "change_detection",
                "inputs": {
                    "image_t1": "<from_user>",
                    "image_t2": "<from_user>",
                },
            }],
            "query_type": "simple",
            "original_language": "zh",
        }

    monkeypatch.setattr(agent, "_mllm_parse_intent", bad_mllm_plan)

    result = agent.process_detailed("介绍一下你的能力")

    assert result.intent["query_type"] == "chat"
    assert result.plan == []
    assert "变化检测" in result.response
    assert all(not tool.calls for tool in tools.values())


def test_image_task_without_image_fails_before_module_call():
    agent, tools = build_agent()

    result = agent.process_detailed("图中有多少艘船？")

    assert result.plan == []
    assert "requires image input" in result.response
    assert not tools["object_counting"].calls


def test_two_temporal_images_map_by_alias_and_order():
    agent, _ = build_agent()
    intent = {
        "tasks": [{
            "tool": "change_detection",
            "inputs": {
                "image_t1": "<from_user>",
                "image_t2": "<from_user>",
            },
            "depends_on": [],
        }]
    }

    alias_plan = agent._decompose_task(
        intent, {"before": "before.png", "after": "after.png"}
    )
    assert alias_plan[0].inputs == {
        "image_t1": "before.png",
        "image_t2": "after.png",
    }

    ordered_plan = agent._decompose_task(
        intent, {"first_upload": "one.png", "second_upload": "two.png"}
    )
    assert ordered_plan[0].inputs == {
        "image_t1": "one.png",
        "image_t2": "two.png",
    }


def test_module_error_is_reported_as_failed_step():
    registry = ToolRegistry()
    registry.register(DummyTool(
        "broken",
        [],
        {
            "status": "error",
            "module": "broken",
            "module_version": "0.1.0",
            "inference_time_ms": 1.0,
            "error": "boom",
            "error_type": "RuntimeError",
        },
    ))
    agent = StarVisionAgent(registry, config={})

    steps = agent._execute_plan([TaskPlan("broken", {})])
    assert steps[0].status == "failed"
    assert steps[0].error == "boom"
    assert "boom" in agent._generate_response("test", steps)


def test_end_to_end_counting_passes_image_and_object_type():
    agent, tools = build_agent()
    response = agent.process("图中有多少艘船？", {"image": "ship.png"})

    assert tools["object_counting"].calls[-1]["image"] == "ship.png"
    assert tools["object_counting"].calls[-1]["object_type"] == "ship"
    assert "完成 1 项任务" in response


def test_external_system_prompt_is_loaded(tmp_path):
    prompt = tmp_path / "system.txt"
    prompt.write_text(
        "Custom orchestrator\n{module_list}",
        encoding="utf-8",
    )
    registry = ToolRegistry()
    registry.register(DummyTool("image_captioning", ["image"]))

    agent = StarVisionAgent(
        registry,
        config={
            "orchestrator": {
                "system_prompt_path": str(prompt),
            },
        },
    )

    rendered = agent.get_system_prompt()
    assert rendered.startswith("Custom orchestrator")
    assert "image_captioning" in rendered


def test_agent_does_not_keep_strong_shared_model_reference(
    monkeypatch,
    tmp_path,
):
    model_path = tmp_path / "model"
    model_path.mkdir()

    class FakeRuntime:
        model = object()
        processor = object()
        loaded_precision = "int4"

        def load(self):
            return self

    runtime = FakeRuntime()
    monkeypatch.setattr(
        "orchestrator.src.agent.get_shared_mllm_runtime",
        lambda config: runtime,
    )

    agent = StarVisionAgent(
        ToolRegistry(),
        config={
            "system": {"device": "cpu"},
            "orchestrator": {
                "mllm_model": str(model_path),
                "mllm_precision": "int4",
                "mllm_local_files_only": True,
            },
        },
    )

    assert agent.mllm_runtime is runtime
    assert agent.mllm is None
    assert agent.mllm_processor is None
