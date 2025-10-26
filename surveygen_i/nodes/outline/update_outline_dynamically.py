from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Tuple

from langgraph.types import Command

from surveygen_i.nodes.writing.write_subsection_rag_node import (
    extract_subsection_info,
    render_long_memory_full_blueprint,
)
from surveygen_i.nodes.writing_plan_controller.writing_plan_node import (
    prune_structure_trace_graph_with_strengths,
    break_cycles_by_strength,
    reorder_writing_plan_with_parallel_index,
    attach_all_dependencies_to_plan,
    trace_single_subsection,
)
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.json_utils import parse_json
from surveygen_i.tools.log_utils import log_step


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def validate_outline_integrity(written_pairs: List[Tuple[str, str]] | set[Tuple[str, str]], updated_outline: Dict[str, Any]) -> None:
    """Ensure all already-written subsections still exist after update.

    Raises:
        ValueError: if any written subsection was removed or renamed.
    """
    updated_set = {
        (sec.get("section_title", ""), sub.get("subsection_title", ""))
        for sec in updated_outline.get("sections", [])
        for sub in sec.get("subsections", [])
    }
    for section, subsection in written_pairs:
        if (section, subsection) not in updated_set:
            raise ValueError(f"Subsection removed or renamed: ({section}::{subsection})")


async def reorder_writing_plan_with_structure(
    llm_service: Any,
    writing_plan: List[Dict[str, Any]],
    survey_outline: Dict[str, Any],
    state: Dict[str, Any],
):
    """Rebuild plan order using LLM-traced dependencies and parallel indices."""
    subsections = extract_subsection_info(survey_outline)

    # 1) LLM dependency tracing (parallelized)
    trace_tasks = [trace_single_subsection(llm_service, current, subsections, state) for current in writing_plan]
    trace_results_list = await asyncio.gather(*trace_tasks)
    trace_results = {k: v for k, v in trace_results_list}

    # 2) Hard/soft pruning
    pruned_graph, soft_deps = prune_structure_trace_graph_with_strengths(trace_results)

    # 3) Break cycles while keeping weakest edges as soft deps
    cycle_free_graph, removed_edges = break_cycles_by_strength(pruned_graph, trace_results)
    for src, tgt in removed_edges:
        soft_deps.setdefault(tgt, []).append(src)
        # Log at a low verbosity to avoid flooding stdout
        # log_step(state, "DynamicOutlineUpdate", "SoftDependency Added", f"{src} => {tgt} (removed to break cycle)")

    # 4) Reorder and attach dependencies
    reordered = reorder_writing_plan_with_parallel_index(writing_plan, cycle_free_graph)
    reordered = attach_all_dependencies_to_plan(
        reordered,
        hard_dependencies=cycle_free_graph,
        soft_dependencies=soft_deps,
    )

    return reordered, cycle_free_graph, soft_deps


# -----------------------------------------------------------------------------
# Main entry
# -----------------------------------------------------------------------------

async def update_outline_dynamically(state: Dict[str, Any], llm_service: Any) -> Dict[str, Any] | Command:
    """Dynamically update outline after some subsections are finished, then re-plan.

    Workflow:
      1. If no finished subsections, skip.
      2. Ask LLM for structural recommendations (merge/rename/add/delete/reorder).
      3. Apply safe updates (never touching finished subsections).
      4. Regenerate and reorder the remaining writing plan with dependency reasoning.
      5. Persist updated outline and plan; route back to WritingPlan.
    """
    written_contents: Dict[str, Dict[str, Any]] = state.get("subsection_contents", {})
    written_subsections = [v for v in written_contents.values() if v.get("done", False)]

    if not written_subsections:
        log_step(state, "DynamicOutlineUpdate", "No finished subsections, skipping update", "")
        return state

    written_set: set[Tuple[str, str]] = {(v["section"], v["subsection"]) for v in written_subsections}
    written_list = [{"section": s, "subsection": t} for s, t in written_set]

    original_plan = state.get("writing_plan", [])
    completed_plan = [item for item in original_plan if (item["section_title"], item["subsection_title"]) in written_set]
    remaining_plan = [item for item in original_plan if (item["section_title"], item["subsection_title"]) not in written_set]

    # Build long-term memory context for the reviser
    memory_context = render_long_memory_full_blueprint(
        contents=written_contents,
        all_subsections=extract_subsection_info(state["survey_outline"]),
    )

    # Ask for structure revision suggestions
    revision_prompt = load_prompt("outline/structure_revision_planning").format(
        current_outline=json.dumps(state["survey_outline"], indent=2, ensure_ascii=False),
        written_subsection_list=json.dumps(written_list, indent=2, ensure_ascii=False),
        memory_context=memory_context,
    )
    response = await call_llm(llm_service, revision_prompt)

    try:
        parsed = parse_json(response)
    except Exception:
        log_step(state, "DynamicOutlineUpdate", "JSON parse error", response[:500])
        raise

    recommendations = parsed.get("recommendations", [])

    if not recommendations:
        log_step(state, "DynamicOutlineUpdate", "No structural changes", "")
        state["outline_update_needed"] = False
        return Command(goto="WritingPlan", update=state)

    # Apply safe recommendations
    updated_outline = apply_outline_recommendations(
        original_outline=state["survey_outline"],
        recommendations=recommendations,
        written_subsection_set=written_set,
    )

    validate_outline_integrity(written_set, updated_outline)

    # Persist new outline
    state["survey_outline"] = updated_outline

    # Rebuild plan for remaining subsections only
    topic = state.get("research_topic", "")
    explanation = state.get("explanation", "")
    subsections = extract_subsection_info(updated_outline)

    plan_prompt = load_prompt("writing_plan_controller/writing_plan_generation").format(
        topic=topic,
        explanation=explanation,
        subsections=json.dumps(subsections, indent=2, ensure_ascii=False),
    )
    log_step(state, "WritingPlanAgent", "Generating writing plan", "Sending outline to LLM")
    plan_response = await call_llm(llm_service, plan_prompt)

    parsed_plan = parse_json(plan_response)
    new_full_plan = parsed_plan.get("writing_plan", [])
    unwritten_plan = [p for p in new_full_plan if (p["section_title"], p["subsection_title"]) not in written_set]

    updated_remaining_plan, graph, soft_deps = await reorder_writing_plan_with_structure(
        llm_service,
        writing_plan=unwritten_plan,
        survey_outline=updated_outline,
        state=state,
    )

    # Shift indices after the last completed item
    max_index = max([x.get("index", -1) for x in completed_plan], default=-1)
    for item in updated_remaining_plan:
        item["index"] = item.get("index", 0) + max_index + 1

    full_plan = completed_plan + updated_remaining_plan

    # Update state with plan + dependency graphs
    state["writing_plan"] = full_plan
    state["structure_trace_graph"] = graph
    state["soft_structure_dependencies"] = soft_deps

    # Persist artifacts
    writing_dir = os.path.join(state.get("output_base_dir", "."), "writing")
    _ensure_dir(writing_dir)
    with open(os.path.join(writing_dir, f"writing_plan_updated_{max_index}.json"), "w", encoding="utf-8") as f:
        json.dump(full_plan, f, indent=2, ensure_ascii=False)
    with open(os.path.join(writing_dir, f"survey_outline_updated_{max_index}.json"), "w", encoding="utf-8") as f:
        json.dump(updated_outline, f, indent=2, ensure_ascii=False)

    log_step(
        state,
        "DynamicOutlineUpdate",
        "Outline and plan updated",
        f"{len(updated_remaining_plan)} subsections re-planned",
    )

    state["outline_update_needed"] = False
    return Command(goto="WritingPlan", update=state)


# -----------------------------------------------------------------------------
# Transformation rules
# -----------------------------------------------------------------------------

def apply_outline_recommendations(
    original_outline: Dict[str, Any],
    recommendations: List[Dict[str, Any]],
    written_subsection_set: set[Tuple[str, str]],
) -> Dict[str, Any]:
    """Apply LLM structural recommendations safely.

    Supported actions: rename, delete, merge, add, reorder.
    Invariants enforced:
      - Never mutate an already written subsection.
      - Keep sections within reasonable bounds (e.g., avoid deleting to < 2 subs, adding > 6 subs).
    """
    import copy

    updated_outline = copy.deepcopy(original_outline)
    section_map = {sec["section_title"]: sec for sec in updated_outline.get("sections", [])}

    def find_subsection(section_title: str, subsection_title: str):
        section = section_map.get(section_title)
        if not section:
            return None, None
        for sub in section.get("subsections", []) or []:
            if sub.get("subsection_title") == subsection_title:
                return sub, section
        return None, section

    for rec in recommendations:
        action = rec.get("action")
        # print debug lines only when necessary; keep code clean
        # print(f"Processing action: {action}\n{json.dumps(rec, indent=2, ensure_ascii=False)}")

        if action == "rename":
            section = rec["target"]["section_title"]
            old_title = rec["target"]["subsection_title"]
            new_title = rec["new_title"]
            if (section, old_title) in written_subsection_set:
                continue
            sub, _ = find_subsection(section, old_title)
            if sub:
                sub["subsection_title"] = new_title

        elif action == "delete":
            section = rec["target"]["section_title"]
            title = rec["target"]["subsection_title"]
            if (section, title) in written_subsection_set:
                continue
            sec = section_map.get(section)
            if not sec:
                continue
            if len(sec.get("subsections", [])) <= 2:
                # Do not over-prune small sections
                continue
            sec["subsections"] = [s for s in sec.get("subsections", []) if s.get("subsection_title") != title]

        elif action == "merge":
            tgt_sec = rec["target"]["section_title"]
            tgt_sub = rec["target"]["subsection_title"]
            src_sec = rec["with"]["section_title"]
            src_sub = rec["with"]["subsection_title"]
            if (src_sec, src_sub) in written_subsection_set:
                continue
            src_sub_obj, src_parent = find_subsection(src_sec, src_sub)
            if src_sub_obj and src_parent:
                src_parent["subsections"] = [s for s in src_parent.get("subsections", []) if s.get("subsection_title") != src_sub]
                # Optional: append a note into target description (left to downstream refinement)

        elif action == "add":
            section = rec["section_title"]
            new_title = rec["subsection_title"]
            new_desc = rec.get("subsection_description", "")
            insert_after = rec.get("insert_after")
            sec = section_map.get(section)
            if not sec:
                continue
            if len(sec.get("subsections", [])) >= 6:
                continue
            existing_titles = {s.get("subsection_title", "") for s in sec.get("subsections", [])}
            if new_title in existing_titles:
                continue
            new_sub = {"subsection_title": new_title, "subsection_description": new_desc}
            if insert_after:
                for idx, sub in enumerate(sec.get("subsections", [])):
                    if sub.get("subsection_title") == insert_after:
                        sec["subsections"].insert(idx + 1, new_sub)
                        break
                else:
                    sec.setdefault("subsections", []).append(new_sub)
            else:
                sec.setdefault("subsections", []).append(new_sub)

        elif action == "reorder":
            section = rec["section_title"]
            new_order = rec.get("subsection_titles", [])
            sec = section_map.get(section)
            if not sec:
                continue
            all_subs = sec.get("subsections", [])
            written_titles = {sub.get("subsection_title") for sub in all_subs if (section, sub.get("subsection_title")) in written_subsection_set}
            written_subs = [sub for sub in all_subs if sub.get("subsection_title") in written_titles]
            unwritten_subs = {sub.get("subsection_title"): sub for sub in all_subs if sub.get("subsection_title") not in written_titles}
            reordered = [unwritten_subs[t] for t in new_order if t in unwritten_subs]
            sec["subsections"] = written_subs + reordered

    # Optional: duplicate check
    for section in updated_outline.get("sections", []) or []:
        seen: set[Tuple[str, str]] = set()
        for sub in section.get("subsections", []) or []:
            key = (section.get("section_title", ""), sub.get("subsection_title", ""))
            if key in seen:
                # warn but continue
                pass
            seen.add(key)

    return updated_outline
