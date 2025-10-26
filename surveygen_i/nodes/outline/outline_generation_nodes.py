from __future__ import annotations

import json
import os
import re
from typing import List, Dict, Any

from surveygen_i.tools.log_utils import log_step
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.outline_formatter import render_outline_markdown
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.extract_text_from_pdf import extract_text_from_pdf_without_references
from surveygen_i.tools.json_utils import parse_json


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def extract_subsection_list(outline_json: Dict[str, Any]) -> List[Dict[str, str]]:
    """Flatten outline JSON into a list of subsection dicts.

    Expected input schema:
        {
            "sections": [
                {
                    "section_title": str,
                    "section_description": str,
                    "subsections": [
                        {"subsection_title": str, "subsection_description": str}, ...
                    ],
                }, ...
            ]
        }
    """
    result: List[Dict[str, str]] = []
    for section in outline_json.get("sections", []) or []:
        sec_title = section.get("section_title", "")
        sec_desc = section.get("section_description", "")
        for subsection in section.get("subsections", []) or []:
            result.append(
                {
                    "section_title": sec_title,
                    "section_description": sec_desc,
                    "subsection_title": subsection.get("subsection_title", ""),
                    "subsection_description": subsection.get("subsection_description", ""),
                }
            )
    return result


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_outline_files(base_dir: str, filename_prefix: str, outline: Dict[str, Any]) -> None:
    """Persist outline to JSON and Markdown under base_dir.

    Creates two files:
      - {filename_prefix}_survey_outline.json
      - {filename_prefix}_survey_outline.md
    """
    _ensure_dir(base_dir)
    json_path = os.path.join(base_dir, f"{filename_prefix}_survey_outline.json")
    md_path = os.path.join(base_dir, f"{filename_prefix}_survey_outline.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(outline, f, indent=2, ensure_ascii=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_outline_markdown(outline))


def _extract_first_int(text: str, default: int = 0) -> int:
    match = re.search(r"\d+", text or "")
    return int(match.group()) if match else default


# -----------------------------------------------------------------------------
# Main nodes
# -----------------------------------------------------------------------------

async def outline_generation_node(state: Dict[str, Any], llm_service: Any):
    """Generate a paper-grounded survey outline.

    Strategy:
      1) Prefer review papers to bootstrap a structure (if available).
      2) Otherwise, fall back to a title+abstract-driven outline.
    Side effects: saves outline to `{output_base_dir}/writing/*`.
    """
    log_step(state, "OutlineGenAgent", "Generating rough outline...", "Preparing paper list and prompt")

    topic = state.get("research_topic", "")
    explanation = state.get("explanation", "")

    # Prefer filtered sets when available; fallback to raw paper_records
    papers = []
    if state.get("filtered_sets") and state["filtered_sets"].get("global::global"):
        papers = state["filtered_sets"]["global::global"]
        log_step(state, "OutlineGenAgent", "Source papers", f"Used filtered_sets['global::global'] ({len(papers)} papers)")
    elif state.get("paper_records"):
        papers = state["paper_records"]
        log_step(state, "OutlineGenAgent", "Source papers", f"Used paper_records ({len(papers)} papers)")
    else:
        log_step(state, "OutlineGenAgent", "No paper records found", "Empty input for outline generation")
        state["survey_outline"] = {}
        return state

    # ----- Step 1: review-guided outline (if possible)
    review_papers: List[Dict[str, Any]] = []
    for p in papers:
        pub_types = p.get("publicationTypes")
        if isinstance(pub_types, list) and "Review" in pub_types:
            review_papers.append(p)

    if review_papers:
        # Score reviews for relevance, keep top-2
        review_scores = []
        for paper in review_papers:
            relevance_prompt = load_prompt("outline/review_relevance_score").format(
                topic=topic,
                topic_description=explanation,
                title=paper.get("title", ""),
                abstract=paper.get("abstract", ""),
            )
            score_text = await call_llm(llm_service, relevance_prompt)
            score = _extract_first_int(score_text, default=0)
            review_scores.append((score, paper))

        top_reviews = [p for _, p in sorted(review_scores, key=lambda x: x[0], reverse=True)[:2]]

        all_review_outlines: List[Dict[str, str]] = []
        for paper in top_reviews:
            pdf_path = paper.get("file_path")
            if not (pdf_path and os.path.exists(pdf_path)):
                continue
            full_text = extract_text_from_pdf_without_references(pdf_path)
            if not (full_text and full_text.strip()):
                continue

            review_outline_prompt = load_prompt("outline/extract_outline_from_review").format(
                topic=topic,
                full_texts=f"Title: {paper.get('title', '')}\n\n{full_text.strip()}",
            )
            response = await call_llm(llm_service, review_outline_prompt)
            all_review_outlines.append({"title": paper.get("title", ""), "outline": (response or "").strip()})

        if all_review_outlines:
            # Build inputs and synthesize a final outline from multiple reviews
            paper_list_text = "\n".join(
                f"---\npaper_title: {p.get('title','')}\n\npaper_content:\n\n{p.get('abstract', '')}" for p in papers
            ) + "\n---"

            outline_text_block = "\n\n".join(
                f"---\nReview Title: {o['title']}\n\n{o['outline']}" for o in all_review_outlines
            )

            final_outline_prompt = load_prompt("outline/generate_final_outline_from_review_outlines").format(
                topic=topic,
                explanation=explanation,
                paper_list=paper_list_text,
                review_outlines=outline_text_block,
            )
            response = await call_llm(llm_service, final_outline_prompt)
            parsed = parse_json(response)

            if isinstance(parsed, dict) and "outline" in parsed:
                outline = parsed["outline"]
                state["survey_outline"] = outline
                state["subsections"] = extract_subsection_list(outline)
                _save_outline_files(os.path.join(state["output_base_dir"], "writing"), "final", outline)
                log_step(state, "OutlineGenAgent", "Review-based outline success", f"Used {len(all_review_outlines)} review outlines")
                return state

        log_step(state, "OutlineGenAgent", "Review-based outline failed", "Falling back to default method")

    # ----- Step 2: fallback to title+abstract-driven outline
    paper_list_text = "\n".join(
        f"---\npaper_title: {p.get('title','')}\n\npaper_content:\n\n{p.get('abstract', '')}" for p in papers
    ) + "\n---"

    prompt = load_prompt("outline/rough_outline").format(
        topic=topic,
        explanation=explanation,
        paper_list=paper_list_text,
    )

    response = await call_llm(llm_service, prompt)
    parsed = parse_json(response)

    if not (isinstance(parsed, dict) and "outline" in parsed):
        log_step(state, "OutlineGenAgent", "Failed to parse outline", str(parsed))
        state["survey_outline"] = {}
        return state

    outline = parsed["outline"]
    state["survey_outline"] = outline
    state["subsections"] = extract_subsection_list(outline)
    _save_outline_files(os.path.join(state["output_base_dir"], "writing"), "final", outline)

    log_step(state, "OutlineGenAgent", "Outline generation complete", "Saved to JSON + Markdown")
    return state


async def outline_generation_node_ablation(state: Dict[str, Any], llm_service: Any):
    """Generate an *ungrounded* outline using only topic + explanation (ablation)."""
    log_step(
        state,
        "OutlineGenAgent-Ablation",
        "Generating ungrounded outline (no papers)...",
        "Prompting LLM with topic only",
    )

    topic = state.get("research_topic", "")
    explanation = state.get("explanation", "")

    if not topic or not explanation:
        log_step(state, "OutlineGenAgent-Ablation", "Missing topic or explanation", "Abort")
        state["survey_outline"] = {}
        return state

    prompt = load_prompt("outline/ablation_topic_only").format(topic=topic, explanation=explanation)
    response = await call_llm(llm_service, prompt)
    parsed = parse_json(response)

    if not (isinstance(parsed, dict) and "outline" in parsed):
        log_step(state, "OutlineGenAgent-Ablation", "Failed to parse outline", str(parsed))
        state["survey_outline"] = {}
        return state

    outline = parsed["outline"]
    state["survey_outline"] = outline
    state["subsections"] = extract_subsection_list(outline)
    _save_outline_files(os.path.join(state["output_base_dir"], "writing_ablation"), "ablation", outline)

    log_step(state, "OutlineGenAgent-Ablation", "Ablation outline generation complete", "Saved to JSON + Markdown")
    return state
