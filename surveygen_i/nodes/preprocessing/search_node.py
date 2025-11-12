import os
import re
import json
import asyncio
import pandas as pd

from tenacity import AsyncRetrying, retry_if_exception_type, wait_exponential, stop_never
from pandas.errors import EmptyDataError
from langgraph.types import Command, Send

from surveygen_i.tools.semantic_scholar import AdvancedBasicSearch
from surveygen_i.tools.paper_download import PDFDownloader
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.json_utils import parse_json
from surveygen_i.tools.log_utils import log_step


# ===============================================================
# Search Node: global or subsection-level paper search pipeline
# ===============================================================
async def search_node(state, llm_service):
    """
    Run the paper search-and-prep pipeline for either:
      - Global preprocessing (no current_subsection), or
      - Subsection-level retrieval during writing (with current_subsection).

    Pipeline:
      Step 0  : Intent clarification (global or subsection-specific)
      Step 1  : Keyword generation
      Step 2  : Semantic search (Semantic Scholar wrapper)
      Step 2.5: Vector-score prefiltering
      Step 3  : LLM relevance scoring (async, concurrent)
      Step 4  : Filtering by relevance score (with fallback)
      Step 5  : PDF download + merge status
      Next    : Build vectorstore (Send/Command depending on scope)

    Side effects:
      - Updates multiple keys in `state` (keyword_sets, filtered_sets, etc.)
      - Writes CSVs to output directories for inspection.
    """
    # Determine scope and base metadata
    cur = state.get("current_subsection")
    topic = state.get("research_topic", "")
    explanation = state.get("explanation", "")
    state["title"] = topic  # keep title in sync with topic

    if cur:  # Subsection-level search during writing
        source_type = "subsection"
        source_id = f"{cur['section_title']}::{cur['subsection_title']}"
        section_title = cur.get("section_title", "")
        section_description = cur.get("section_description", "")
        subsection_title = cur.get("subsection_title", "")
        subsection_description = cur.get("subsection_description", "")
    else:  # Initial global search during preprocessing
        source_type = "global"
        source_id = "global"

    # Tag used across logs and outputs
    tag = f"{source_type}::{source_id}"

    # -----------------------------------------------------------
    # Step 0: Intent Clarification (global or subsection-level)
    # -----------------------------------------------------------
    if source_id == "global":
        # Global-level clarification
        prompt = load_prompt("preprocessing/parse_user_intent").format(
            topic=topic, explanation=explanation
        )
        response = await call_llm(llm_service, prompt, mode="json")
        parsed = parse_json(response)

        topic = parsed["clarified_topic"]
        explanation = parsed["clarified_explanation"]
        log_step(
            state,
            f"UserIntentParser::{tag}",
            "Clarified topic and explanation",
            json.dumps(parsed, indent=2),
        )

        # Persist clarified values back into state
        state["research_topic"] = topic
        state["explanation"] = explanation

    else:
        # Subsection-level clarification
        prompt = load_prompt("preprocessing/parse_user_intent_subsection").format(
            section_title=section_title,
            section_description=section_description,
            subsection_title=subsection_title,
            subsection_description=subsection_description,
        )
        response = await call_llm(llm_service, prompt, mode="json")
        parsed = parse_json(response)

        clarified_subsection_title = parsed.get("clarified_topic", subsection_title)
        clarified_subsection_description = parsed.get(
            "clarified_explanation", subsection_description
        )

        log_step(
            state,
            f"UserIntentParser::{tag}",
            "Clarified subsection topic and explanation",
            json.dumps(parsed, indent=2),
        )

    # ----------------------------
    # Step 1: Keyword Generation
    # ----------------------------
    log_step(state, f"KeywordGenAgent::{tag}", "Generating keywords", f"Tag: {tag}")

    if cur:  # subsection-level keywords
        prompt = load_prompt("preprocessing/keyword_generation").format(
            topic=clarified_subsection_title,
            explanation=clarified_subsection_description,
        )
    else:  # global-level keywords
        prompt = load_prompt("preprocessing/keyword_generation").format(
            topic=topic,
            explanation=explanation,
        )

    keywords = []
    # Retry loop until keywords are returned (kept exactly as your original logic)
    while not keywords:
        response = await call_llm(llm_service, prompt, mode="keywords")
        parsed = parse_json(response)
        keywords = parsed.get("keywords", [])
        if not keywords:
            log_step(
                state,
                f"KeywordGenAgent::{tag}",
                "Attempt failed",
                "No keywords, retrying...",
            )

    log_step(
        state,
        f"KeywordGenAgent::{tag}",
        "Parsed keywords from LLM",
        json.dumps(keywords, indent=2),
    )
    state.setdefault("keyword_sets", {})[tag] = keywords

    # --------------------
    # Step 2: Paper Search
    # --------------------
    log_step(
        state,
        f"PaperSearchAgent::{tag}",
        "Starting paper search",
        f"Using {len(keywords)} keywords",
    )
    searcher = AdvancedBasicSearch(
        llm_service=llm_service,
        keywords=keywords,
        start_year=state["start_year"],
        end_year=state["end_year"],
        limit=state["paper_limit_per_keyword"],
        expand_limit=state["expand_top_n_papers"],
        log_func=lambda thought, obs: log_step(
            state, f"PaperSearchAgent::{tag}", thought, obs
        ),
    )

    if cur:
        results = searcher.search(
            topic=clarified_subsection_title,
            explanation=clarified_subsection_description,
        )
    else:
        results = searcher.search(topic=topic, explanation=explanation)

    # Tag each result with its source tag
    for p in results:
        p["__source_tag"] = tag

    # Persist raw search results
    csv_dir = os.path.join(state["output_base_dir"], "csvs")
    os.makedirs(csv_dir, exist_ok=True)
    searcher.save_to_csv(
        results, os.path.join(csv_dir, f"papers_raw_{tag.replace('::', '_')}.csv")
    )

    # Save unique bibtex entries into the master .bib (ACM-style pathing)
    def save_unique_bibtex(papers, filename):
        """
        Append unique BibTeX entries to `filename`.
        Uniqueness is determined by BibTeX keys found in the file content.
        """
        seen = set()

        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as f:
                content = f.read()
                existing_keys = re.findall(r"@\w+\{([^,]+),", content)
                seen.update(existing_keys)

        with open(filename, "a", encoding="utf-8") as f:
            for p in papers:
                bib = p.get("bibtex", "").strip()
                key = p.get("bibkey", "").strip()
                if bib and key and key not in seen:
                    f.write("\n" + bib + "\n\n")
                    seen.add(key)

    acm_dir = os.path.join(state["output_base_dir"], "acm")
    save_unique_bibtex(results, os.path.join(acm_dir, "references_master.bib"))

    log_step(
        state,
        f"PaperSearchAgent::{tag}",
        "Search complete",
        f"{len(results)} papers retrieved",
    )

    # --------------------------------------------------------
    # Step 2.5: Pre-filter by vector similarity (score_norm)
    # --------------------------------------------------------
    scores = [r["score"] for r in results]
    min_score, max_score = min(scores), max(scores)
    for r in results:
        r["score_norm"] = (
            (r["score"] - min_score) / (max_score - min_score)
            if max_score != min_score
            else 0.0
        )
    results = [r for r in results if r["score_norm"] >= 0.3]
    log_step(
        state,
        f"RelevanceAnalysisAgent::{tag}",
        "Filtered by score_norm ≥ 0.3",
        f"{len(results)} papers retained",
    )

    # -----------------------------
    # Step 3: LLM Relevance Scoring
    # -----------------------------
    log_step(
        state, f"RelevanceAnalysisAgent::{tag}", "Starting relevance scoring", ""
    )
    if cur:
        scored = await relevance_scoring_async(
            results=results,
            topic=clarified_subsection_title,
            explanation=clarified_subsection_description,
            tag=tag,
            llm_service=llm_service,
            state=state,
            max_concurrency=20,
        )
    else:
        scored = await relevance_scoring_async(
            results=results,
            topic=topic,
            explanation=explanation,
            tag=tag,
            llm_service=llm_service,
            state=state,
            max_concurrency=20,
            glob=True,
        )

    df_scored = pd.DataFrame(scored)

    # Save scored results to CSV
    csv_path = os.path.join(
        state["output_base_dir"], "csvs", f"papers_scored_{tag.replace('::', '_')}.csv"
    )
    df_scored.to_csv(csv_path, index=False)
    log_step(
        state,
        f"RelevanceAnalysisAgent::{tag}",
        "Relevance scoring complete",
        f"{len(df_scored)} papers scored",
    )

    # -------------
    # Step 4: Filter
    # -------------
    log_step(
        state,
        f"FilterAgent::{tag}",
        "Filtering relevant papers (based on relevance_score)",
        "",
    )

    df = pd.DataFrame(scored)
    if df.empty or "relevance_score" not in df.columns:
        log_step(
            state,
            f"FilterAgent::{tag}",
            "Empty or invalid relevance scoring result",
            "No papers to filter",
        )
        return state
    else:
        df = df.sort_values(by="relevance_score", ascending=False)

    # Thresholds and caps (unchanged from your code)
    THRESHOLD = 70      # Minimum hybrid score for inclusion
    MAX_RETAIN = 30     # Maximum number of papers to retain
    MIN_RETAIN = 5      # Fallback minimum if none meet threshold

    filtered_df = df[df["relevance_score"] >= THRESHOLD]

    # Fallback: ensure at least MIN_RETAIN
    if len(filtered_df) == 0:
        log_step(
            state,
            f"FilterAgent::{tag}",
            "Threshold filtering returned 0 papers",
            f"Using fallback: top {MIN_RETAIN}",
        )
        filtered_df = df.head(MIN_RETAIN)
    else:
        filtered_df = filtered_df.head(MAX_RETAIN)

    # Persist filtered set
    csv_dir = os.path.join(state["output_base_dir"], "csvs")
    os.makedirs(csv_dir, exist_ok=True)
    filtered_df.to_csv(
        os.path.join(csv_dir, f"filtered_{tag.replace('::', '_')}.csv"), index=False
    )
    log_step(
        state,
        f"FilterAgent::{tag}",
        f"Filter complete | Strategy: Score ≥ {THRESHOLD} (fallback to top-{MIN_RETAIN} if needed)",
        f"{len(filtered_df)} papers retained",
    )

    # -----------------------
    # Step 5: PDF Download
    # -----------------------
    log_step(state, f"DownloadPDFAgent::{tag}", "Starting PDF download", "")

    try:
        output_dir = state["output_base_dir"]
        pdf_dir = os.path.join(output_dir, "pdfs")

        downloader = PDFDownloader(
            save_dir=pdf_dir,
            arxiv_only=state.get("arxiv_only", False)
        )
        temp_csv = os.path.join(csv_dir, f"papers_download_input_{tag.replace('::', '_')}.csv")
        filtered_df.to_csv(temp_csv, index=False)

        download_result_df = await downloader.process_csv(temp_csv)

        # Join original filtered_df with download status/paths
        merged_df = pd.merge(
            filtered_df,
            download_result_df[["paperId", "status", "file_path"]],
            on="paperId",
            how="left",
        )

    except EmptyDataError:
        # If CSV was empty, mark as skipped (preserve shape)
        log_step(state, f"DownloadPDFAgent::{tag}", "Skip PDF download", "Empty CSV")
        merged_df = filtered_df.copy()
        merged_df["status"] = "skipped"
        merged_df["file_path"] = ""

    # Save merged final set back to state and disk
    final_records = merged_df.to_dict(orient="records")
    state["filtered_sets"][tag] = final_records

    merged_df.to_csv(
        os.path.join(csv_dir, f"papers_final_{tag.replace('::', '_')}.csv"), index=False
    )
    log_step(
        state,
        f"DownloadPDFAgent::{tag}",
        "PDF download complete",
        f"{merged_df['status'].value_counts().to_dict() if 'status' in merged_df else {}}",
    )

    # Routing based on scope
    if cur:
        # Subsection: mark preprocessing and continue with BuildVectorstore
        cur["trigger_additional_search"] = False
        state["current_subsection"] = cur
        key = f"{cur['section_title']}::{cur['subsection_title']}"
        if "preprocessed_subsections" not in state:
            state["preprocessed_subsections"] = set()
        state["preprocessed_subsections"].add(key)

        return Send(
            "BuildVectorstore",
            {
                "current_subsection": state["current_subsection"],
                **state,
            },
        )
    else:
        # Global: jump to BuildVectorstore
        return Command(goto="BuildVectorstore", update=state)


# ===============================================================
# Relevance Scoring (Async, Concurrent)
# ===============================================================
async def score_single_paper(
    paper,
    topic,
    explanation,
    tag,
    llm_service,
    text_column,
    state,
    semaphore,
    glob=False,
):
    """
    Score a single paper's relevance using the LLM.

    Concurrency:
      - Protected by an asyncio.Semaphore to cap concurrent LLM calls.

    Robustness:
      - Tenacity retry with exponential backoff (infinite retries as per original).
    """
    async with semaphore:
        title = paper.get("title", "[No Title]")
        text = paper.get(text_column, "").strip()

        if not text:
            # No abstract/text to score
            paper.update({"relevance": "No Abstract", "relevance_score": 0})
            log_step(
                state, f"RelevanceAnalysisAgent::{tag}", f"{title}", "Skipped (no abstract)"
            )
            return paper

        prompt_name = "preprocessing/relevance_analysis_glob" if glob else "preprocessing/relevance_analysis"
        prompt = load_prompt(prompt_name).format(
            topic=topic, explanation=explanation, abstract=text
        )

        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception_type(Exception),
                wait=wait_exponential(multiplier=1, min=1, max=20),
                stop=stop_never,
                reraise=True,
            ):
                with attempt:
                    response = await call_llm(llm_service, prompt)
                    result = parse_json(response)

        except Exception as e:
            log_step(
                state, f"RelevanceAnalysisAgent::{tag}", f"{title}", f"LLM error: {e}"
            )
            result = {}

        paper.update(
            {
                "relevance": result.get("relevance", "error"),
                "relevance_score": result.get("relevance_score", 0),
            }
        )
        return paper


async def relevance_scoring_async(
    results,
    topic,
    explanation,
    tag,
    llm_service,
    state,
    max_concurrency=10,
    glob=False,
):
    """
    Concurrently score a batch of papers with the LLM.

    Args:
        results: list[dict] — search results to score
        topic, explanation: relevance context
        tag: for logging
        max_concurrency: semaphore cap for LLM calls
        glob: if True, use the global relevance prompt variant

    Returns:
        scored: list[dict] with 'relevance' and 'relevance_score' added
    """
    semaphore = asyncio.Semaphore(max_concurrency)

    tasks = [
        score_single_paper(
            p,
            topic,
            explanation,
            tag,
            llm_service,
            state["text_column"],
            state,
            semaphore,
            glob,
        )
        for p in results
    ]
    scored = await asyncio.gather(*tasks)

    # Persist per-tag scored results
    csv_dir = os.path.join(state["output_base_dir"], "csvs")
    state.setdefault("relevance_scores_sets", {})[tag] = scored
    pd.DataFrame(scored).to_csv(
        os.path.join(csv_dir, f"papers_scored_{tag.replace('::', '_')}.csv"), index=False
    )

    return scored
