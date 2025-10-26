import asyncio
import re

from langgraph.types import Send

from surveygen_i.tools.figures_generation import generate_forest_latex
from surveygen_i.tools.json_utils import parse_json_list, parse_json, parse_json_str_list
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.prompts import load_prompt

# ===============================================================
# Main node: generate all structure figures (overview + per-section)
# ===============================================================
async def generate_structure_figures_node(state, llm):
    """
    Generate conceptual structure figures for the survey:
      - Step 0: Full-survey overview with all sections
      - Step 1: Selected section-level structures
    Each figure includes both JSON (hierarchical structure)
    and LaTeX code for rendering in the final paper.
    """
    print("[Start] Generating structure figures (JSON + Forest LaTeX)")
    outline = state["survey_outline"]
    subsection_contents = state["new_subsection_contents"]
    rag_contexts = state.get("rag_contexts", {})

    figures_by_location = []

    # --- Step 0: Generate full-survey overview structure ---
    print("[Step 0] Generating full-survey overview structure JSON with section labels")
    try:
        merged_blocks = []
        section_map = {}
        for i, section in enumerate(outline["sections"], 1):
            sec_title = section["section_title"]
            for j, subsection in enumerate(section["subsections"], 1):
                sub_title = subsection["subsection_title"]
                key = f"{sec_title}::{sub_title}"
                loc = f"{i}.{j}"
                content = subsection_contents.get(key, {}).get("content", "")
                rag = rag_contexts.get(key, "")
                section_map[loc] = {"content": content, "rag": rag}
                merged_blocks.append(f"## {loc} {sub_title}\n{content}\n\nRAG:\n{rag}")

        prompt = load_prompt("postprocessing/figures/generate_full_survey_structure").format(
            outline_json=outline,
            research_topic=state.get("title", "Untitled Survey"),
            research_explanation=state.get("explanation", ""),
            full_content="\n\n".join(merged_blocks),
        )

        raw = await call_llm(llm, prompt)
        overview_json = parse_json(raw)

        # --- Step 0.5: Enrich overview leaves with bibkeys ---
        enriched_overview = await enrich_structure(overview_json, llm, section_map)
        forest_ready = convert_to_forest_latex_format(enriched_overview)
        forest_latex = generate_forest_latex(
            forest_ready,
            wrap_in_latex=True,
            caption="Full-survey conceptual structure with reference mapping",
            label="fig:full_survey_structure",
        )

        figures_by_location.append(
            {
                "location": "1.999",
                "section_title": outline["sections"][0]["section_title"],
                "latex_code": forest_latex,
                "description": "Full survey overview structure with bibkeys",
            }
        )

        state["survey_overview_figure"] = {
            "latex_code": forest_latex,
            "json": enriched_overview,
            "caption": "Auto-generated full-survey structure overview with key references",
        }
        print("Full-survey structure figure generated (with bibkeys).")

    except Exception as e:
        print(f"Failed to generate full-survey figure: {e}")

    # --- Step 1: Generate per-section structure figures ---
    print("[Step 1] Selecting figure-worthy sections")
    try:
        prompt = load_prompt("postprocessing/figures/figure_structure_plan").format(
            outline_json=outline,
            research_topic=state.get("title", ""),
            research_explanation=state.get("explanation", ""),
        )
        raw = await call_llm(llm, prompt)
        plans = parse_json_list(raw)
        print(plans)
        print(f"Selected {len(plans)} local sections for figures")
    except Exception as e:
        print(f"Failed to plan structure figures: {e}")
        return state

    # --- Step 2: Process selected section plans concurrently ---
    results = await asyncio.gather(
        *[
            process_structure_plan(plan, outline, subsection_contents, rag_contexts, llm)
            for plan in plans
        ]
    )

    figures_by_location.extend([r for r in results if r])
    state["structure_figures"] = figures_by_location
    print(f"Generated {len(figures_by_location)} structure figures (with bibkeys)")

    # Send control back to the next node in the LangGraph pipeline
    return Send(node="ExportFinalSurvey", arg=state)

# ===============================================================
# Enrich leaf nodes in the conceptual structure with BibTeX keys
# ===============================================================
async def enrich_leaf_bibkeys(leaf: str, llm, section_map: dict):
    """
    For a given leaf text (e.g., 'Self-supervised Learning [2.1]'),
    find its corresponding subsection content and RAG context,
    extract relevant bibkeys using LLM, and append them to the leaf.
    """
    locations = re.findall(r"\[(\d+\.\d+)\]", leaf)
    matched_text = "\n".join([section_map.get(loc, {}).get("content", "") for loc in locations])
    matched_rag = "\n".join([section_map.get(loc, {}).get("rag", "") for loc in locations])

    if not matched_text and not matched_rag:
        print(f"[SKIP] No matched content for: {leaf}")
        return leaf

    bibkeys = await extract_bibkeys_for_leaf(llm, leaf, matched_text, matched_rag)
    if bibkeys:
        return f"{leaf} [Bibkeys: {', '.join(bibkeys)}]"
    return leaf


async def enrich_structure(obj, llm, section_map):
    """
    Recursively traverse a nested structure (dict/list/str)
    and enrich each string leaf with corresponding bibkeys.
    """
    if isinstance(obj, dict):
        return {k: await enrich_structure(v, llm, section_map) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [await enrich_structure(v, llm, section_map) for v in obj]
    elif isinstance(obj, str):
        return await enrich_leaf_bibkeys(obj, llm, section_map)
    return obj


# ===============================================================
# Extract BibTeX keys for a single leaf using LLM
# ===============================================================
async def extract_bibkeys_for_leaf(llm, leaf_text, matched_content, matched_rag):
    """
    Given a leaf text, its related content, and RAG context,
    call an LLM prompt to extract the most relevant citation bibkeys.
    """
    prompt = load_prompt("postprocessing/figures/extract_leaf_bibkeys").format(
        leaf=leaf_text,
        content=matched_content,
        rag_context=matched_rag,
    )
    try:
        raw = await call_llm(llm, prompt)
        bibkeys = parse_json_str_list(raw)[:10]
        return bibkeys
    except Exception as e:
        print(f"Failed to extract bibkeys for leaf '{leaf_text}': {e}")
        return []


# ===============================================================
# Convert enriched structure (JSON) into LaTeX-compatible forest format
# ===============================================================
def convert_to_forest_latex_format(structure_dict):
    """
    Convert a nested JSON structure (with bibkey annotations)
    into a LaTeX-compatible dictionary for the 'forest' diagram.
    """

    def recurse(obj):
        if isinstance(obj, dict):
            result = {}
            for k, v in obj.items():
                new_key = format_key(k)
                if isinstance(v, str):
                    new_val = format_val(v)
                    result[new_key] = new_val
                else:
                    result[new_key] = recurse(v)
            return result
        else:
            return obj

    def format_key(text):
        """Format the node title and hyperlink its section label."""
        title = re.sub(r"\[.*?\]", "", text).strip()
        match = re.search(r"\[(\d+\.\d+)\]", text)
        section = match.group(1) if match else None
        if section:
            return f"\\mbox{{\\hyperref[subsec:{section}]{{[{section}]}}}} {title}"
        return title

    def format_val(text):
        """Convert [Bibkeys: ...] to a LaTeX \\cite{} command."""
        match = re.search(r"\[Bibkeys:\s*(.*?)\]", text)
        bibkeys = match.group(1).strip() if match else ""
        if bibkeys:
            return f"{{\\strut\\textnormal{{\\cite{{{bibkeys}}}}}}}"
        return ""

    return recurse(structure_dict)


# ===============================================================
# Utility to extract subsection location markers like [1.2]
# ===============================================================
def extract_locations(leaf):
    return re.findall(r"\[(\d+\.\d+)\]", leaf)


# ===============================================================
# Generate a structure figure for one section
# ===============================================================
async def process_structure_plan(plan, outline, subsection_contents, rag_contexts, llm):
    """
    Process one figure-generation plan:
      1. Locate the section/subsections by index.
      2. Generate a structure JSON via LLM.
      3. Enrich structure leaves with bibkeys.
      4. Convert to forest LaTeX and return figure info.
    """
    location = plan.get("location")
    scope = plan.get("scope")
    description = plan.get("description", "")
    section_title = ""
    content_blocks = []
    section_map = {}

    # --- STEP 1: Match section by location ---
    for i, section in enumerate(outline["sections"], 1):
        sec_title = section["section_title"]
        if str(i) == location:
            section_title = sec_title
            for j, subsection in enumerate(section["subsections"], 1):
                sub_title = subsection["subsection_title"]
                loc = f"{i}.{j}"
                key = f"{sec_title}::{sub_title}"
                content = subsection_contents.get(key, {}).get("content", "")
                rag = rag_contexts.get(key, "")
                content_blocks.append((loc, sub_title, content, rag))
                section_map[loc] = {"content": content, "rag": rag}
            break

    if not content_blocks:
        print(f"Could not resolve content for location {location}")
        return None

    # --- STEP 2: Generate structure JSON using LLM ---
    try:
        content_blocks_str = "\n\n".join(
            [f"## {sub_title} [{loc}]\n{content}" for loc, sub_title, content, _ in content_blocks]
        )
        rag_context = "\n\n".join([r for _, _, _, r in content_blocks])

        structure_prompt = load_prompt("postprocessing/figures/generate_structure_json").format(
            title=scope,
            description=description,
            content_blocks=content_blocks_str,
            rag_contexts=rag_context,
        )

        raw = await call_llm(llm, structure_prompt)
        structure_json = parse_json(raw)
    except Exception as e:
        print(f"Structure generation failed for {location}: {e}")
        return None

    # --- STEP 3: Bibkey enrichment and LaTeX rendering ---
    try:
        enriched_json = await enrich_structure(structure_json, llm, section_map)
        forest_ready = convert_to_forest_latex_format(enriched_json)
        forest_latex = generate_forest_latex(
            forest_ready,
            wrap_in_latex=True,
            caption=f"Conceptual structure of Section {location}: {section_title}",
            label=f"fig:structure-sec{location}",
        )

        return {
            "location": location,
            "section_title": section_title,
            "latex_code": forest_latex,
            "json": enriched_json,
            "description": description,
        }
    except Exception:
        # print(f"Bibkey enrichment failed for {location}: {e}")
        return None


