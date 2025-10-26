import os
import json
import random
import asyncio
import networkx as nx

from collections import deque

from surveygen_i.tools.json_utils import parse_json
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.log_utils import log_step


# ===============================================================
# Writing Plan Node
# ===============================================================

async def writing_plan_node(state, llm_service):
    """
    Build a dependency-aware writing plan from the outline.

    Steps:
      0) If a plan already exists in state, skip.
      1) Extract all subsections from the outline.
      2) Ask LLM to generate an initial 'writing_plan'.
      3) For each subsection, ask LLM to infer structure dependencies
         (trace graph with strengths).
      4) Prune weak dependencies, break cycles by weakest edges,
         and reorder plan into parallelizable index groups.
      5) Attach hard/soft dependencies to the plan, persist artifacts, return state.
    """
    if "writing_plan" in state:
        log_step(state, "WritingPlanAgent", "Writing plan exists", "Skip")
        return state

    topic = state["research_topic"]
    explanation = state["explanation"]
    outline = state["survey_outline"]

    # 1) Extract all subsections (flat list with metadata)
    subsections = extract_subsection_info(outline)

    # 2) Generate initial writing plan (LLM)
    plan_prompt = load_prompt("writing_plan_controller/writing_plan_generation").format(
        topic=topic,
        explanation=explanation,
        subsections=json.dumps(subsections, indent=2),
    )
    log_step(state, "WritingPlanAgent", "Generating writing plan", "Sending outline to LLM")
    plan_response = await call_llm(llm_service, plan_prompt)

    try:
        parsed = parse_json(plan_response)
        plan = parsed.get("writing_plan", [])
        log_step(state, "WritingPlanAgent", "Writing plan generated", f"{len(plan)} subsections planned")
    except Exception as e:
        log_step(state, "WritingPlanAgent", "Failed to parse writing plan", str(e))
        return state

    # 3) Generate structure trace graph per subsection (LLM)
    log_step(state, "WritingPlanAgent", "Generating structure trace graph", "Start reasoning dependencies")

    trace_tasks = [
        trace_single_subsection(llm_service, current, subsections, state)
        for current in subsections
    ]
    trace_results_list = await asyncio.gather(*trace_tasks)
    trace_results = {k: v for k, v in trace_results_list}  # title -> trace data

    # 4) Prune weak dependencies; break cycles; reorder plan into layers (indexes)
    pruned_graph, soft_dependencies = prune_structure_trace_graph_with_strengths(trace_results)

    try:
        cycle_free_graph, removed = break_cycles_by_strength(pruned_graph, trace_results)
        reordered_plan = reorder_writing_plan_with_parallel_index(plan, cycle_free_graph)

        # Anything removed to break cycles becomes a soft dependency
        for src, tgt in removed:
            soft_dependencies.setdefault(tgt, []).append(src)
            print(f"[SoftDependency Added] {src} => {tgt} (was removed to break cycle)")

    except Exception as e:
        log_step(state, "WritingPlanAgent", "Failed to reorder writing plan", str(e))
        return state

    # Attach dependencies to each plan entry
    reordered_plan = attach_all_dependencies_to_plan(
        reordered_plan,
        hard_dependencies=cycle_free_graph,
        soft_dependencies=soft_dependencies,
    )

    # Update state
    state["writing_plan"] = reordered_plan
    state["structure_trace_graph"] = cycle_free_graph
    state["soft_structure_dependencies"] = soft_dependencies

    # 5) Persist results for inspection/repro
    writing_dir = os.path.join(state["output_base_dir"], "writing")
    os.makedirs(writing_dir, exist_ok=True)

    with open(os.path.join(writing_dir, "writing_plan.json"), "w", encoding="utf-8") as f:
        json.dump(state["writing_plan"], f, indent=2, ensure_ascii=False)

    with open(os.path.join(writing_dir, "structure_trace_graph.json"), "w", encoding="utf-8") as f:
        json.dump(cycle_free_graph, f, indent=2, ensure_ascii=False)

    with open(os.path.join(writing_dir, "soft_structure_dependencies.json"), "w", encoding="utf-8") as f:
        json.dump(soft_dependencies, f, indent=2, ensure_ascii=False)

    with open(os.path.join(writing_dir, "structure_trace_raw.json"), "w", encoding="utf-8") as f:
        json.dump(trace_results, f, indent=2, ensure_ascii=False)

    return state


# ===============================================================
# Outline → Flat Subsection List
# ===============================================================

def extract_subsection_info(survey_outline):
    """
    Flatten the survey outline into a list of subsection dicts with metadata.

    Returns:
        list of dicts:
          {
            "section_title": str,
            "section_description": str,
            "subsection_title": str,
            "subsection_description": str
          }
    """
    plan = []
    for section in survey_outline.get("sections", []):
        section_title = section.get("section_title", "")
        section_description = section.get("section_description", "")
        for subsection in section.get("subsections", []):
            plan.append({
                "section_title": section_title,
                "section_description": section_description,
                "subsection_title": subsection.get("subsection_title", ""),
                "subsection_description": subsection.get("subsection_description", ""),
            })
    return plan


# ===============================================================
# Graph Construction / Pruning / Ordering
# ===============================================================

def prune_structure_trace_graph_with_strengths(trace_results, strength_threshold=5):
    """
    Convert raw LLM dependency traces (with strengths) into:
      - pruned_graph: only hard dependencies (>= threshold)
      - soft_dependencies: dependencies below threshold

    Args:
        trace_results: dict[str, dict]
            Each value (trace) may contain:
              - "depends_on": list[str]
              - "dependency_strengths": dict[str, int]
        strength_threshold: int
            Minimum score to keep a dependency as hard.

    Returns:
        (pruned_graph: dict[str, list[str]], soft_dependencies: dict[str, list[str]])
    """
    pruned_graph = {}
    soft_dependencies = {}

    for key, trace in trace_results.items():
        depends_on = trace.get("depends_on", [])
        strengths = trace.get("dependency_strengths", {})
        pruned_graph[key] = []
        soft_dependencies[key] = []

        for dep in depends_on:
            score = strengths.get(dep, 5)  # default to neutral strength
            if score >= strength_threshold:
                pruned_graph[key].append(dep)
            else:
                soft_dependencies[key].append(dep)

    return pruned_graph, soft_dependencies


def break_cycles_by_strength(graph_dict, trace_results):
    """
    Ensure the graph is acyclic by removing the weakest edges in cycles.

    Strategy:
      - While cycles exist, find one cycle and remove the edge(s) with the
        minimum 'dependency_strength'. If multiple are tied, remove one at random.
      - Track removed edges for soft-dependency addition later.

    Returns:
        (new_graph_dict: dict[str, list[str]], removed_edges: list[tuple[src, tgt]])
    """
    G = nx.DiGraph()
    for target, sources in graph_dict.items():
        for src in sources:
            G.add_edge(src, target)

    removed_edges = []

    while not nx.is_directed_acyclic_graph(G):
        try:
            cycle = nx.find_cycle(G, orientation="original")

            # Collect candidate removable edges in this cycle
            candidate_edges = []
            for src, tgt, _ in cycle:
                strength = trace_results.get(tgt, {}).get("dependency_strengths", {}).get(src, 5)
                candidate_edges.append(((src, tgt), strength))

            # Remove one of the weakest edges
            min_strength = min(s for (_, s) in candidate_edges)
            weakest_edges = [e for e, s in candidate_edges if s == min_strength]
            edge_to_remove = random.choice(weakest_edges)

            G.remove_edge(edge_to_remove[0], edge_to_remove[1])
            removed_edges.append(edge_to_remove)

        except nx.NetworkXNoCycle:
            break

    if removed_edges:
        print("[CycleBreaker] Removed edges to break cycles:")
        for edge in removed_edges:
            print(f"  - {edge[0]} -> {edge[1]}")

    # Rebuild adjacency dict from the now-DAG
    new_graph_dict = {node: [] for node in G.nodes()}
    for src, tgt in G.edges():
        new_graph_dict[tgt].append(src)

    return new_graph_dict, removed_edges


def reorder_writing_plan_with_parallel_index(plan, pruned_graph):
    """
    Assign a parallelizable 'index' to each subsection using topological levels.

    The level (index) is computed as the number of edges on the longest path
    from any source node to the node; nodes with the same level can be written
    in parallel.

    Args:
        plan: list[dict]  — initial LLM plan (without or with provisional index)
        pruned_graph: dict[str, list[str]]  — hard dependencies only

    Returns:
        new_plan: list[dict] with updated 'index'
    """
    title_to_plan_entry = {item["subsection_title"]: item for item in plan}

    # Build graph from titles
    G = nx.DiGraph()
    for title in title_to_plan_entry:
        G.add_node(title)
    for target, sources in pruned_graph.items():
        for src in sources:
            if src in title_to_plan_entry and target in title_to_plan_entry:
                G.add_edge(src, target)

    if not nx.is_directed_acyclic_graph(G):
        raise RuntimeError("Structure trace graph contains cycles even after pruning.")

    # Kahn-style layering (topological levels)
    in_degree = {node: G.in_degree(node) for node in G.nodes()}
    queue = deque()
    level_map = {}

    for node in G.nodes():
        if in_degree[node] == 0:
            queue.append(node)
            level_map[node] = 0

    while queue:
        node = queue.popleft()
        current_level = level_map[node]
        for succ in G.successors(node):
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                level_map[succ] = current_level + 1
                queue.append(succ)

    # Copy back into plan
    new_plan = []
    for title, entry in title_to_plan_entry.items():
        new_entry = entry.copy()
        new_entry["index"] = level_map.get(title, 0)
        new_plan.append(new_entry)

    return new_plan


def attach_all_dependencies_to_plan(plan, hard_dependencies, soft_dependencies):
    """
    Annotate each plan item with:
      - 'depends_on': list of hard dependencies (DAG edges)
      - 'soft_depends_on': pruned (weaker) dependencies
    """
    for entry in plan:
        title = entry["subsection_title"]
        hard_deps = hard_dependencies.get(title, [])
        soft_deps = soft_dependencies.get(title, [])
        if hard_deps:
            entry["depends_on"] = hard_deps
        if soft_deps:
            entry["soft_depends_on"] = soft_deps
    return plan


# ===============================================================
# LLM Calls (Per-Subsection Trace)
# ===============================================================

async def trace_single_subsection(llm_service, current, all_subsections, state):
    """
    Ask the LLM to infer the structural dependencies for a single subsection.

    Returns:
        (key, trace_dict) where key is the current subsection title, and
        trace_dict is expected to contain 'depends_on' and 'dependency_strengths'.
        On failure, returns an empty dict for this key.
    """
    trace_prompt = load_prompt("writing_plan_controller/structure_trace_generation").format(
        current_title=current["subsection_title"],
        current_description=current["subsection_description"],
        subsections=json.dumps(all_subsections, indent=2),
    )
    try:
        trace_response = await call_llm(llm_service, trace_prompt)
        trace_data = parse_json(trace_response)
        key = current["subsection_title"]
        # log_step(state, "WritingPlanAgent", f"Trace for [{key}]", f"Depends on: {trace_data.get('depends_on', [])}")
        return key, trace_data
    except Exception:
        # log_step(state, "WritingPlanAgent", f"Trace failed for [{current['subsection_title']}]", str(e))
        return current["subsection_title"], {}


