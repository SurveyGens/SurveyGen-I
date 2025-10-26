from __future__ import annotations

import json
import os
from typing import Any, Dict

from surveygen_i.nodes.outline.outline_generation_nodes import extract_subsection_list
from surveygen_i.tools.json_utils import parse_json
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.log_utils import log_step
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.outline_formatter import render_outline_markdown


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_outline(outline: Dict[str, Any], out_dir: str) -> None:
    """Persist outline to JSON and Markdown under `out_dir`.

    Files written:
      - final_survey_outline.json
      - final_survey_outline.md
    """
    _ensure_dir(out_dir)
    json_path = os.path.join(out_dir, "final_survey_outline.json")
    md_path = os.path.join(out_dir, "final_survey_outline.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(outline, f, indent=2, ensure_ascii=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_outline_markdown(outline))


async def refine_outline_node(state: Dict[str, Any], llm_service: Any):
    """Refine an existing outline with an LLM and persist results.

    Expects in state:
      - research_topic: str
      - explanation: str
      - survey_outline: Dict[str, Any]
      - output_base_dir: str

    Produces/updates in state:
      - survey_outline (refined)
      - subsections (flattened list for downstream writing)
    """
    topic = state.get("research_topic", "")
    explanation = state.get("explanation", "")
    outline = state.get("survey_outline", {})

    prompt = load_prompt("outline/refine_outline").format(
        topic=topic,
        explanation=explanation,
        outline=json.dumps(outline, indent=2, ensure_ascii=False),
    )

    response = await call_llm(llm_service, prompt)
    log_step(state, "RefineOutline", "LLM Response", response)

    try:
        parsed = parse_json(response) or {}
        refined_outline = parsed.get("outline", {})

        # Update state
        state["survey_outline"] = refined_outline
        state["subsections"] = extract_subsection_list(refined_outline)

        # Persist
        writing_dir = os.path.join(state.get("output_base_dir", "."), "writing")
        _save_outline(refined_outline, writing_dir)

        log_step(state, "RefineOutline", "Outline refined", "Saved updated outline to JSON & Markdown")

    except Exception as e:  # keep robust: never crash the graph
        log_step(state, "RefineOutline", "Failed to parse refined outline", str(e))

    return state
