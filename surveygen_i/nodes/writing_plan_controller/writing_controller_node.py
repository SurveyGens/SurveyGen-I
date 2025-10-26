from langgraph.types import Send, Command
from surveygen_i.tools.log_utils import log_step


# ===============================================================
# Utility Functions
# ===============================================================

def get_written_set(state) -> set[tuple[str, str]]:
    """
    Return a set of (section_title, subsection_title) tuples
    representing all subsections already marked as 'done'
    in the pipeline state.
    """
    return {
        (v["section"], v["subsection"])
        for v in state.get("subsection_contents", {}).values()
        if v.get("done")
    }


def get_next_unwritten_group(state) -> list[dict]:
    """
    Determine which subsections are next to be written.

    Logic:
      1. Compare the full writing plan to what's already written.
      2. Select unwritten subsections.
      3. From those, return all with the smallest (earliest) index.
         → This enables parallel writing of subsections with the same index.
    """
    written = get_written_set(state)
    plan = state.get("writing_plan", [])

    unwritten = [
        item for item in plan
        if (item["section_title"], item["subsection_title"]) not in written
    ]

    if not unwritten:
        return []

    # Find the smallest index group among unwritten subsections
    min_index = min(item["index"] for item in unwritten)
    return [item for item in unwritten if item["index"] == min_index]


# ===============================================================
# Writing Router Node
# ===============================================================
async def writing_router_node(state, llm_service):
    """
    The Writing Router controls the progression of the writing plan.

    It:
      - Checks which subsections remain unwritten.
      - Dispatches groups of subsections (same index) to the controller.
      - Triggers outline updates when a group is completed.
      - Ends the writing phase when all subsections are finished.
    """
    log_step(state, "WritingRouter", "Checking writing_plan...", "")

    # Initialize tracking sets if missing in state
    if "dispatched_index_set" not in state:
        state["dispatched_index_set"] = set()
    if "updated_index_set" not in state:
        state["updated_index_set"] = set()

    group = get_next_unwritten_group(state)
    print("group", group)

    # === All subsections are done → move to Final Refinement ===
    if not group:
        log_step(state, "WritingRouter", "All done → FinalRefinement", "")
        return Send(node="FinalRefinement", arg=state)

    current_index = group[0]["index"]

    # === Case 1: Current index group has already been dispatched ===
    if current_index in state["dispatched_index_set"]:
        all_done = all(
            state.get("subsection_contents", {}).get(
                f"{item['section_title']}::{item['subsection_title']}", {}
            ).get("done", False)
            for item in group
        )
        if not all_done:
            log_step(
                state,
                "WritingRouter",
                f"Group {current_index} dispatched, waiting for all to finish...",
                ""
            )
            return state

    # === Case 2: New group just finished → trigger outline update ===
    else:
        if current_index > 0 and current_index not in state["updated_index_set"]:
            log_step(
                state,
                "WritingRouter",
                f"Group {current_index} finished, triggering outline update",
                ""
            )
            state["outline_update_needed"] = True
            state["updated_index_set"].add(current_index)

    # === Perform outline update if flagged ===
    if (
        state.get("outline_update_needed", False)
        and state.get("enable_outline_update", True)

    ):
        log_step(state, "WritingRouter", f"Updating outline after index {current_index - 1}", "")
        return Send("UpdateOutline", state)

    # === Dispatch next group for writing ===
    state["dispatched_index_set"].add(current_index)
    log_step(state, "WritingRouter", f"Dispatching index group {current_index}", f"{len(group)} subsections")

    # Parallel dispatch: one Send per subsection in the group
    return [
        Send("WritingController", {**state, "current_subsection": item})
        for item in group
    ]


# ===============================================================
# Writing Controller Node
# ===============================================================
async def writing_controller_node(state: dict):
    """
    The Writing Controller decides what to do for each subsection:
      - Trigger additional search if required.
      - Start writing if the subsection has not been written yet.
      - Mark subsection as done once written and return to writing plan.
    """
    cur = state.get("current_subsection")
    section = cur["section_title"]
    subsection = cur["subsection_title"]
    key = f"{section}::{subsection}"

    # === Step 1: Trigger additional search if requested ===
    if cur.get("trigger_additional_search", False):
        log_step(state, "WritingController", f"🔍 Triggering additional search for {section} > {subsection}", "")
        return Send(
            node="CombinedPreprocessing",
            arg={**state, "current_subsection": cur}
        )

    # === Step 2: If subsection not yet written, start writing ===
    if key not in state.get("subsection_contents", {}):
        return Send(
            node="WriteSubsections",
            arg={**state, "current_subsection": cur}
        )

    # === Step 3: Mark as completed and update state ===
    state["subsection_contents"][key]["done"] = True

    # Use Command to jump back to the WritingPlan node
    # (This updates key components of the state used for planning and resumption.)
    return Command(
        goto="WritingPlan",
        update={
            "keyword_sets": state["keyword_sets"],
            "filtered_sets": state["filtered_sets"],
            "vectorstore_paths": state["vectorstore_paths"],
            "subsection_contents": state["subsection_contents"],
            "generated_tables": state["generated_tables"],
            "dispatched_index_set": state["dispatched_index_set"],
        },
    )
