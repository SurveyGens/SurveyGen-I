import os
import json
import asyncio
from typing import List, Dict, Any

from langgraph.types import Send

from surveygen_i.tools.citation_trace_and_enrichment import process_all_docs_parallel
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.json_utils import parse_json
from surveygen_i.tools.log_utils import log_step
from surveygen_i.tools.rag_retrival_utils import (
    get_combined_rag_context,
    render_enriched_rag_context,
    render_rag_context,
)


# ====================== MAIN NODE ===========================

async def write_subsection_node(state: dict, llm_service: Any, embedding, reranker) -> Send:
    """
    End-to-end agent to draft a single subsection.

    Pipeline:
      1) Context retrieval:
         - Pull prior memory (already written subsections).
         - Load global + local vectorstores, perform combined RAG with reranking.
         - Optionally run citation tracing/enrichment on retrieved docs.
      2) Structure generation (LLM) from memory + RAG.
      3) Best-of-N drafts (LLM), pick best variant (LLM judge).
      4) Multi-step refinement: structure rewrite → scholarly polish → readability boost.
      5) Save results:
         - Update `state['subsection_contents'][key]`
         - Persist debug artifacts and combined .md/.json outputs.
      6) Extract terminology mapping for memory.

    Side-effects:
      - Writes enriched RAG contexts, debug files, subsection content, and terminology.
      - Updates `state['rag_contexts']` and `state['subsection_contents']`.

    Returns:
      Send → "WritingController" with updated state.
    """
    sub = state.get("current_subsection")
    if not sub:
        log_step(state, "WriteSubsections", "No target subsection found", "Check writing_plan")
        return state

    section_title = sub["section_title"]
    section_description = sub["section_description"]
    subsection_title = sub["subsection_title"]
    subsection_description = sub["subsection_description"]
    query = f"{subsection_title}: {subsection_description}"
    key = f"{section_title}::{subsection_title}"
    tag_local = f"subsection::{section_title}::{subsection_title}"
    tag_global = "global::global"
    structure_graph = state.get("structure_trace_graph", {})
    print(structure_graph)

    # ==================== STEP 1: Context Retrieval =====================
    # Memory injection
    full_memory = state.get("subsection_contents", {})  # keys: Section::Subsection
    all_subsections = extract_subsection_info(state["survey_outline"])

    debug_memory_dir = os.path.join(state["output_base_dir"], "debug", "memory", key.replace("::", "__"))

    # Retrieve relevant vectorstores (global + local if present)
    subset_paths = {
        tag: state["vectorstore_paths"][tag]
        for tag in [tag_global, tag_local]
        if tag in state.get("vectorstore_paths", {})
    }

    # Retrieve RAG documents using combined index and reranker
    retrieved_docs = await get_combined_rag_context(query, subset_paths, embedding, reranker)

    # Optionally enrich RAG snippets with citation tracing
    use_enriched = state.get("citation_trace", True)
    if use_enriched:
        results = await process_all_docs_parallel(
            sub_docs=retrieved_docs,
            query=query,
            subsection_title=subsection_title,
            subsection_description=subsection_description,
            embedding=embedding,
            reranker=reranker,
            llm_service=llm_service,
            state=state,
            key=key,
        )
        final_rag_context = render_enriched_rag_context(results)
    else:
        results = retrieved_docs
        final_rag_context = render_rag_context(results)

    # Cache RAG context for downstream steps
    state["rag_contexts"][key] = final_rag_context

    # Persist enriched RAG for inspection
    debug_dir = os.path.join(state["output_base_dir"], "debug", "rag_contexts")
    os.makedirs(debug_dir, exist_ok=True)
    with open(os.path.join(debug_dir, f"enriched_rag_{tag_local}.md"), "w", encoding="utf-8") as f:
        f.write(final_rag_context)

    # ==================== STEP 2: Structure Generation =====================
    # Prepare long-term memory blueprint (prior content/terminology/structures)

    memory_context = render_long_memory_full_blueprint(full_memory, all_subsections, debug_memory_dir)


    # Ask LLM for subsection structure (points + mode)
    structure_prompt = load_prompt("writing/generate_subsection_structure").format(
        subsection_title=subsection_title,
        subsection_description=subsection_description,
        memory_context=memory_context,
        retrieved_context=final_rag_context,
    )
    structure_response = await call_llm(llm_service, structure_prompt)
    print(structure_response)

    structure_response = parse_json(structure_response)
    structure_mode = structure_response.get("structure_mode", "flat_bullet")
    skeleton = structure_response.get("points")

    # === Step 2: One-pass full subsection generation with Best-of-N ===
    subsection_debug_dir = os.path.join(
        state["output_base_dir"], "debug", "subsection_outputs", key.replace("::", "__")
    )
    os.makedirs(subsection_debug_dir, exist_ok=True)

    async def generate_full_variant(i: int) -> Dict[str, Any]:
        """
        Generate one full-draft variant using the structure and RAG context.
        Saves raw outputs under the subsection debug folder.
        """
        prompt = load_prompt("writing/agentic_subsection_writing").format(
            subsection_title=subsection_title,
            subsection_description=subsection_description,
            structure=skeleton,
            structure_mode=structure_mode,
            retrieved_context=final_rag_context,
        )
        try:
            response = await call_llm(llm_service, prompt)
            variant_path = os.path.join(subsection_debug_dir, f"variant_{i + 1}.md")
            with open(variant_path, "w", encoding="utf-8") as f:
                f.write(response.strip())
            return {"variant_index": i + 1, "text": response.strip()}
        except Exception as e:
            return {"variant_index": i + 1, "text": "", "error": str(e)}

    # Generate N candidates concurrently
    N = 3  # number of variants
    variants = await asyncio.gather(*[generate_full_variant(i) for i in range(N)])

    # Select the best variant (LLM judge) or fallback to the only one
    if len(variants) > 1:
        text_block = "\n\n".join([f"### Variant {v['variant_index']}:\n\n{v['text']}" for v in variants])
        sel_prompt = load_prompt("writing/select_best_variant").format(variants=text_block)
        chosen = parse_json(await call_llm(llm_service, sel_prompt)).get("best_variant")
        best = next(v["text"] for v in variants if v["variant_index"] == chosen)
    else:
        best = variants[0]["text"]

    # Save selected best draft
    final_path = os.path.join(subsection_debug_dir, "subsection_written.md")
    with open(final_path, "w", encoding="utf-8") as f:
        f.write(best.strip())
    final_response = best.strip()

    # Step 4.1: Structural reorganization (keep intent + structure alignment)
    refine_prompt_step1 = load_prompt("writing/refine_step1_structure_rewrite").format(
        subsection_title=subsection_title,
        subsection_description=subsection_description,
        paragraphs=final_response,
        structure=skeleton,
        structure_mode=structure_mode,
    )
    structured_response = await call_llm(llm_service, refine_prompt_step1)

    # Step 4.2: Scholarly style polishing (citations/precision)
    refine_prompt_step2 = load_prompt("writing/refine_step2_scholarly_polish").format(
        subsection_title=subsection_title,
        subsection_description=subsection_description,
        paragraphs=structured_response,
        retrieved_context=final_rag_context,
    )
    final_response = await call_llm(llm_service, refine_prompt_step2)

    # Step 4.3: Readability pass
    refine_prompt_step3 = load_prompt("writing/refine_step3_readability_boost").format(
        subsection_title=subsection_title,
        subsection_description=subsection_description,
        paragraphs=final_response,
    )
    final_response = await call_llm(llm_service, refine_prompt_step3)

    # =============== STEP 5: Save & Log ====================
    log_step(state, f"WriteSubsections::{key}", "Subsection written", f"{section_title} > {subsection_title}")

    # STEP 6: Terminology Extraction & Save to memory
    term_prompt = load_prompt("writing/extract_terminology_mapping").format(
        subsection_title=subsection_title,
        content=final_response,
    )
    term_map = parse_json(await call_llm(llm_service, term_prompt))

    # Post-process title redundancies, etc.
    final_response = postprocess_final_output(final_response, structure_mode, subsection_title)

    # Write into state
    state.setdefault("subsection_contents", {})[key] = {
        "section": section_title,
        "subsection": subsection_title,
        "content": final_response,
        "structure": skeleton,
        "terminology": term_map,
    }

    # Persist artifacts
    output_base = state["output_base_dir"]
    sub_dir = os.path.join(output_base, "writing", "subsection_contents")
    os.makedirs(sub_dir, exist_ok=True)

    safe_filename = f"{section_title}__{subsection_title}".replace(" ", "_").replace("/", "_")
    with open(os.path.join(sub_dir, f"{safe_filename}.md"), "w", encoding="utf-8") as f:
        f.write(f"{final_response.strip()}\n")

    with open(os.path.join(output_base, "writing", "subsection_contents.json"), "w", encoding="utf-8") as f:
        json.dump(state["subsection_contents"], f, indent=2, ensure_ascii=False)

    # Create a concatenated markdown for quick preview
    with open(os.path.join(output_base, "writing", "subsection_contents.md"), "w", encoding="utf-8") as f:
        last_sec = None
        items = list(state["subsection_contents"].values())
        items.sort(key=lambda x: (x["section"], x["subsection"]))
        for item in items:
            if item["section"] != last_sec:
                f.write(f"## {item['section']}\n\n")
                last_sec = item["section"]
            f.write(f"### {item['subsection']}\n\n{item['content']}\n\n")

    # Handoff
    return Send("WritingController", {"current_subsection": state["current_subsection"], **state})


# ====================== Utils ===========================

def postprocess_final_output(text: str, structure_mode: str, subsection_title: str) -> str:
    """
    Final text cleanup to remove redundant self-headers (e.g., '#### SubsectionTitle').

    Preserves all other content verbatim.
    """
    lines = text.strip().splitlines()
    cleaned_lines = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.lower().startswith("####"):
            title_candidate = stripped[4:].strip().lower()
            target_title = subsection_title.strip().lower()
            if title_candidate == target_title:
                continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_subsection_info(survey_outline):
    """
    Flatten the survey_outline into a list of subsection dicts with metadata.

    Accepts either a dict or a JSON-encoded string of that dict.
    """
    # Ensure survey_outline is parsed
    if isinstance(survey_outline, str):
        try:
            survey_outline = json.loads(survey_outline)
        except Exception as e:
            raise ValueError(f"Failed to parse survey_outline JSON: {e}")

    plan = []
    for section in survey_outline.get("sections", []):
        section_title = section["section_title"]
        section_description = section.get("section_description", "")
        for subsection in section.get("subsections", []):
            plan.append({
                "section_title": section_title,
                "section_description": section_description,
                "subsection_title": subsection.get("subsection_title", ""),
                "subsection_description": subsection.get("subsection_description", ""),
            })
    return plan


def get_dependency_path(structure_graph: dict, current_key: str):
    """
    Fetch dependency path from the pre-computed structure graph, if any.
    """
    return structure_graph.get(current_key, [])


def render_long_memory_full_blueprint(
    contents: Dict[str, Dict],
    all_subsections: List[Dict],
    debug_dir: str = None,
) -> str:
    """
    Build a 'long-term memory' blueprint:
      - For each subsection, include: terminology, structure points, and headings.
      - Emits a markdown blueprint and optionally stores it in a debug folder.

    Returns:
      Markdown string used as input to LLM structure generation.
    """
    parts = ["# Long-Term Writing Memory\n"]
    section_counter = {}
    section_index = 0

    for idx, sub in enumerate(all_subsections):
        sec_title = sub["section_title"]
        sub_title = sub["subsection_title"]
        sid = f"{sec_title}::{sub_title}"

        if sec_title not in section_counter:
            section_index += 1
            section_counter[sec_title] = {"section_index": section_index, "sub_index": 1}
            parts.append(f"\n## {section_index}. {sec_title}\n")
        else:
            section_counter[sec_title]["sub_index"] += 1

        sub_index = section_counter[sec_title]["sub_index"]
        entry = contents.get(sid, {})

        parts.append(f"\n### {section_index}.{sub_index} {sub_title}")

        # === Terminology ===
        term_map = entry.get("terminology", {})
        if term_map:
            parts.append("\n#### Terminology:")
            for term, val in term_map.items():
                if isinstance(val, dict):
                    canonical = val.get("canonical", "")
                    definition = val.get("definition_sentence", "")
                else:
                    canonical = val
                    definition = ""
                line = f"- {term}: {canonical}"
                if definition:
                    line += f' — "{definition}"'
                parts.append(line)
        else:
            parts.append("\n#### Terminology:\n- [No terminology extracted]")

        # === Structure ===
        structure_obj = entry.get("structure", {})
        points = []
        if isinstance(structure_obj, dict):
            points = structure_obj
        elif isinstance(structure_obj, list):
            points = structure_obj  # legacy fallback

        parts.append("\n#### Structure:")
        if not points:
            parts.append("- [No structure available]")
        elif isinstance(points, list):
            for pt in points:
                parts.append(f"- {pt}")
        elif isinstance(points, dict):  # grouped structure
            for group_title, items in points.items():
                parts.append(f"- **{group_title}**:")
                for item in items:
                    parts.append(f"  - {item}")
        else:
            parts.append("- [Unsupported structure format]")

    result = "\n".join(parts)

    # Optional debug dump
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        with open(os.path.join(debug_dir, "long_memory_debug.md"), "w", encoding="utf-8") as f:
            f.write(result)

    return result


def update_memory_after_writing(
    state: dict,
    key: str,
    skeleton: List[str],
    content: str,
    llm_service: Any,
    subsection_title: str,
):
    """
    Update long-term writing memory after a subsection has been written.

    - Stores structure 'points' under `writing_memory.subsection_blueprints`.
    - Extracts terminology again from final content and merges into memory.
    - Saves raw subsection content for blueprint reference.

    Note: Uses `asyncio.run` to call `call_llm` synchronously (kept as-is).
    """
    long_memory = state.setdefault("writing_memory", {})
    blueprint_map = long_memory.setdefault("subsection_blueprints", {})
    blueprint_map[key] = {"points": skeleton}

    term_prompt = load_prompt("writing/extract_terminology_mapping").format(
        subsection_title=subsection_title,
        content=content,
    )
    term_response = asyncio.run(call_llm(llm_service, term_prompt))
    term_result = parse_json(term_response)

    term_map = long_memory.setdefault("terms", {})
    for term, canonical in term_result.items():
        if term not in term_map:
            term_map[term] = {"canonical": canonical, "origin": key}

    long_memory.setdefault("subsection_contents", {})[key] = content
    return state
