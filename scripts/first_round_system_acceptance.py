"""Exercise real MLLM planning, routing, and module execution on six tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.loader import build_module_configs, load_config
from modules import register_all_modules
from orchestrator.src.agent import StarVisionAgent
from orchestrator.src.tool_registry import ToolRegistry
from scripts.first_round_evaluation import (
    collect_environment,
    load_records,
    relative_path,
    resolve_project_path,
    write_json,
)
from shared.mllm_runtime import clear_shared_mllm_runtimes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StarVision real system acceptance")
    parser.add_argument("--report-dir", default="docs/first-round-evaluation")
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--case",
        choices=(
            "all",
            "change_detection",
            "change_captioning",
            "image_captioning",
            "visual_qa",
            "visual_grounding",
            "object_counting",
            "change_composite",
        ),
        default="all",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report_dir = resolve_project_path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        config = load_config()
        registry = ToolRegistry()
        register_all_modules(build_module_configs(config), registry=registry, strict=True)
        agent = StarVisionAgent(registry, config=config)
        cases = build_cases(args.seed)
        if args.case != "all":
            cases = [item for item in cases if item["name"] == args.case]
        reports = [run_case(agent, case) for case in cases]
        passed = agent.is_mllm_available() and all(item["passed"] for item in reports)
        payload = {
            "status": "pass" if passed else "fail",
            "environment": collect_environment(),
            "mllm_available": agent.is_mllm_available(),
            "registered_tools": sorted(registry.list_tools()),
            "cases": reports,
            "wall_time_s": round(time.perf_counter() - started, 3),
        }
    except Exception as error:
        payload = {
            "status": "fail",
            "error_type": type(error).__name__,
            "error": str(error),
            "wall_time_s": round(time.perf_counter() - started, 3),
        }
    finally:
        clear_shared_mllm_runtimes()
    write_json(report_dir / "system_acceptance.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "pass" else 1


def build_cases(seed: int) -> list[dict[str, Any]]:
    records = {name: load_records(name) for name in (
        "change_detection", "change_captioning", "image_captioning",
        "visual_qa", "visual_grounding", "object_counting",
    )}
    pick = lambda name: records[name][seed % len(records[name])]
    change = pick("change_detection")
    caption = pick("change_captioning")
    image_caption = pick("image_captioning")
    vqa = pick("visual_qa")
    grounding = pick("visual_grounding")
    counting = next(item for item in records["object_counting"] if item["object_type"] == "vehicle")
    return [
        case("change_detection", "请检测这两期图像中的变化区域。", change["inputs"], ["change_detection"]),
        case("change_captioning", "请描述这两期图像发生的变化。", caption["inputs"], ["change_captioning"]),
        case("image_captioning", "请详细描述这张遥感图像。", image_caption["inputs"], ["image_captioning"]),
        case("visual_qa", vqa["inputs"]["question"], vqa["inputs"], ["visual_qa"]),
        case("visual_grounding", f"请定位：{grounding['inputs']['referring_expression']}", grounding["inputs"], ["visual_grounding"]),
        case("object_counting", "请统计图中车辆的数量。", counting["inputs"], ["object_counting"]),
        case(
            "change_composite",
            "请检测这两期图像的变化并描述变化内容。",
            change["inputs"],
            ["change_detection", "change_captioning"],
        ),
    ]


def case(name: str, query: str, inputs: Mapping[str, Any], expected_tools: list[str]) -> dict[str, Any]:
    images = {key: value for key, value in inputs.items() if key in {"image", "image_t1", "image_t2"}}
    return {"name": name, "query": query, "images": images, "expected_tools": expected_tools}


def run_case(agent: StarVisionAgent, case_data: Mapping[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    result = agent.process_detailed(str(case_data["query"]), dict(case_data["images"]))
    steps = [
        {
            "task_id": step.plan.task_id,
            "tool": step.plan.tool_name,
            "status": step.status,
            "duration_ms": step.duration_ms,
            "error": step.error,
        }
        for step in result.context.steps
    ]
    actual_tools = [step["tool"] for step in steps]
    expected_tools = list(case_data["expected_tools"])
    passed = actual_tools == expected_tools and all(step["status"] == "success" for step in steps)
    return {
        "name": case_data["name"],
        "query": case_data["query"],
        "images": {key: relative_path(value) for key, value in case_data["images"].items()},
        "mllm_available": agent.is_mllm_available(),
        "intent": result.intent,
        "expected_tools": expected_tools,
        "actual_tools": actual_tools,
        "steps": steps,
        "passed": passed,
        "wall_time_s": round(time.perf_counter() - started, 3),
    }


if __name__ == "__main__":
    raise SystemExit(main())
