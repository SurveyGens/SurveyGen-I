import os
import re
import asyncio
from collections import defaultdict
from typing import Any, Dict, Optional, Tuple, List

import pandas as pd
from langgraph.types import Send

from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.json_utils import parse_json, parse_json_list
from surveygen_i.tools.log_utils import log_step
from surveygen_i.tools.rag_retrival_utils import load_vectorstore


# ===============================================================
# Table generation for a single subsection
# ===============================================================
async def generate_table_for_subsection(
    cur: Dict,
    state: Dict,
    llm_service: Any,
    emb,
    reranker,
) -> Optional[Dict]:
    """
    Create a literature-review table for one subsection.

    Workflow:
      1) Load vectorstore + filtered paper set for this subsection.
      2) If paper count is small (<=5): skip.
      3) If paper count is large (>=10): produce a method-aggregation table.
      4) Otherwise: detect aspects (schema), extract values with RAG+LLM,
         refine cell values, generate caption and export Markdown/CSV/LaTeX.

    Returns:
        Dict describing the generated table metadata:
          - type: "method_aggregation" or "normal" or "none"
          - markdown_path, csv_path, tex_path
          - columns, num_rows, caption, label
        or {"type": "none"} if not generated.
    """
    tag = f"subsection::{cur['section_title']}::{cur['subsection_title']}"
    vs_path = state.get("vectorstore_paths", {}).get(tag)
    paper_set = state.get("filtered_sets", {}).get(tag)

    if not vs_path or not paper_set:
        return {"type": "none"}

    vs = load_vectorstore(vs_path, emb)

    # Drop review papers to focus on primary research
    papers = pd.DataFrame(paper_set)
    papers = papers[~papers["publicationTypes"].apply(lambda x: "Review" in x if isinstance(x, list) else False)]

    output_dir = os.path.join(state["output_base_dir"], "tables", tag.replace("::", "_"))

    # Too few papers → skip
    if len(papers) <= 5:
        return {"type": "none"}

    # Many papers → use method aggregation approach
    if len(papers) >= 10:
        table, paths, focus_aspect, caption, label = await generate_method_aggregation_table(
            cur, papers, vs, emb, llm_service, reranker, output_dir, state
        )
        return {
            "type": "method_aggregation",
            "markdown_path": paths["md"],
            "csv_path": paths["csv"],
            "tex_path": paths["tex"],
            "columns": [focus_aspect, "Papers"],
            "num_rows": len(table),
            "caption": caption,
            "label": label,
        }

    # Medium number of papers → standard table
    aspects = await generate_schema(cur, papers, llm_service, state)
    rows = await extract_values(
        papers, aspects, vs, emb, llm_service, reranker, query_mode="aspect+title+abstract"
    )
    if not rows:
        return {"type": "none"}

    await refine_values(rows, llm_service)

    # Caption/label from small preview
    caption, label = await generate_caption(
        pd.DataFrame(rows).head(3).to_markdown(index=False), len(papers), aspects, llm_service
    )

    table, md_path, csv_path, tex_path = await export_outputs(
        rows, output_dir, papers, aspects, caption, label, llm=llm_service, cur=cur
    )

    return {
        "type": "normal",
        "markdown_path": md_path,
        "csv_path": csv_path,
        "tex_path": tex_path,
        "columns": list(rows[0].keys()) if rows else [],
        "num_rows": len(rows),
        "caption": caption,
        "label": label,
    }


# ===============================================================
# Bulk table generation across subsections (parallelized)
# ===============================================================
async def bulk_generate_tables_node(state: Dict, llm_service: Any, emb, reranker):
    """
    Generate tables for all subsections that requested one in the writing plan.

    - Respects flags set by 'generate_table' in writing_plan.
    - Skips already generated tables (present in state['generated_tables']).
    - Runs up to `concurrency` tasks in parallel.

    Next node:
      - Sends control to "FigureGeneration".
    """
    log_step(state, "BulkGenerateTables", "start", "")

    targets: List[Dict] = []
    done_tags = state.get("generated_tables", {})
    for item in state.get("writing_plan", []):
        if item.get("generate_table", False):
            tag = f"subsection::{item['section_title']}::{item['subsection_title']}"
            if tag not in done_tags:
                targets.append(item)

    if not targets:
        return Send("FigureGeneration", state)

    concurrency = 5
    sem = asyncio.Semaphore(concurrency)

    async def _worker(item: Dict) -> Optional[Tuple[str, Dict]]:
        """Worker that generates a single table with semaphore protection."""
        tag = f"subsection::{item['section_title']}::{item['subsection_title']}"
        async with sem:
            entry = await generate_table_for_subsection(item, state, llm_service, emb, reranker)
        if entry is not None:
            log_step(state, "BulkGenerateTables", f"generated {tag}", "")
            return tag, entry
        return None

    tasks = [_worker(item) for item in targets]
    results = await asyncio.gather(*tasks, return_exceptions=False)

    gen_tables = state.setdefault("generated_tables", {})
    for res in results:
        if res is None:
            continue
        tag, entry = res
        gen_tables[tag] = entry

    log_step(state, "BulkGenerateTables", "all tables done", "")
    return Send("FigureGeneration", state)


# ===============================================================
# LLM helpers for table captions/descriptions
# ===============================================================
async def generate_table_description(table: pd.DataFrame, label: str, subsection_title: str, description: str, llm) -> str:
    """
    Generate a short, LaTeX-friendly description paragraph for a table.

    Returns:
        Cleaned single sentence ending with a period.
    """
    prompt = load_prompt("table/table_summary_generation").format(
        label=label,
        subsection_title=subsection_title,
        subsection_description=description,
        table_content=table.to_markdown(index=False),
    )
    raw = await call_llm(llm, prompt, mode="text")
    return raw.strip().rstrip(".") + "."


# ===============================================================
# Method Aggregation Table (for large paper sets)
# ===============================================================
async def generate_method_aggregation_table(cur, papers, vs, emb, llm_service, reranker, output_dir, state):
    """
    Build a 'method aggregation' table:

    Steps:
      0) Detect the most salient focus aspect for this subsection.
      1) Generate method categories from previously written content.
      2) Classify each paper into one or more categories using RAG + reranker.
      3) Aggregate paper bibkeys per category with minimal thresholding.
      4) Export CSV/MD/LaTeX and produce caption/label and a short description.

    Returns:
        (grouped_table_df, paths_dict, focus_aspect, caption, label)
    """
    section = cur["section_title"]
    subsection = cur["subsection_title"]
    tag = f"{section}::{subsection}"

    written = state.get("subsection_contents", {})
    prior_text = written.get(tag, {}).get("content", "").strip()

    # === Step 0: Detect focus aspect ===
    focus_prompt = load_prompt("table/focus_aspect_detection").format(
        title=cur["subsection_title"],
        description=cur["subsection_description"],
        num_papers=len(papers),
        paper_list="\n".join(f"{i + 1}. {r['title']} — {r['abstract']}" for i, r in papers.iterrows()),
    )
    focus_resp = await call_llm(llm_service, focus_prompt, mode="json")
    focus_aspect = parse_json(focus_resp).get("focus_aspect", "method")
    print(cur["subsection_title"], focus_aspect)

    if not prior_text:
        raise ValueError("No prior written content found for this subsection.")

    # === Step 1: Generate method categories from prior content ===
    category_prompt = load_prompt("table/method_category_generation").format(
        title=subsection,
        description=cur.get("subsection_description", ""),
        prior_text=prior_text,
        M=5,
    )
    cat_resp = await call_llm(llm_service, category_prompt)
    parsed = parse_json(cat_resp)
    selected_categories = parsed.get("selected_categories", {})  # dict[name -> desc]
    if not selected_categories:
        raise ValueError("No method categories generated.")

    method_descriptions = "\n".join([f"- **{k}**: {v}" for k, v in selected_categories.items()])

    # === Step 2: Classify each paper into one or more categories (RAG + reranker) ===
    rows: List[Dict] = []
    for _, row in papers.iterrows():
        bibkey = row["bibkey"]
        abstract = row["abstract"]
        title = row["title"]

        # Retrieval query for this paper
        query = f"{title}. Abstract: {abstract}"
        q_emb = emb.embed_query(query)
        docs = vs.similarity_search_by_vector(q_emb, k=8, filter={"bibkey": bibkey})
        if not docs:
            continue

        pairs = [(query, doc.page_content) for doc in docs]
        scores = await asyncio.to_thread(reranker.predict, pairs, batch_size=32)
        scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        top_docs = [doc for doc, _ in scored_docs[:4]]
        rag_snippets = "\n".join([doc.page_content for doc in top_docs])

        classify_prompt = load_prompt("table/method_multi_classification").format(
            title=title,
            abstract=abstract,
            rag_snippets=rag_snippets,
            category_list=method_descriptions,
        )
        resp = await call_llm(llm_service, classify_prompt, mode="json")
        assigned_categories = parse_json(resp).get("assigned_categories", []) or ["Others"]

        for cat in assigned_categories:
            rows.append({"Category": cat, "Paper": bibkey})

    # === Step 3: Group bibkeys by category with minimal thresholding ===
    df = pd.DataFrame(rows)  # {"Category": cat, "Paper": bibkey}
    exploded_df = df.explode("Category").dropna(subset=["Category"])
    exploded_df["Paper"] = exploded_df["Paper"].apply(lambda x: f"[{x}]")

    grouped = (
        exploded_df.groupby("Category")["Paper"]
        .apply(lambda x: "; ".join(sorted(set(x))))
        .reset_index()
        .sort_values("Category")
    )

    # Filter out weak/rare categories and 'Others'
    min_count = 2
    grouped["PaperList"] = grouped["Paper"].str.findall(r"\[.*?\]")
    grouped["PaperCount"] = grouped["PaperList"].apply(len)
    grouped = grouped[grouped["PaperCount"] >= min_count].drop(columns=["PaperList", "PaperCount"])
    grouped = grouped[grouped["Category"].str.lower() != "others"]
    grouped = grouped.sort_values("Category").reset_index(drop=True)

    # === Step 4: Export (CSV/MD/LaTeX) ===
    os.makedirs(output_dir, exist_ok=True)

    # CSV
    csv_path = os.path.join(output_dir, "method_aggregation.csv")
    grouped.to_csv(csv_path, index=False)

    # Markdown
    md_path = os.path.join(output_dir, "method_aggregation.md")
    grouped.to_markdown(md_path, index=False)
    md_preview = grouped.to_markdown(index=False)

    # Caption + label
    caption, label = await generate_caption(
        table_md=md_preview, num_papers=len(papers), aspects=[focus_aspect], llm=llm_service
    )

    # LaTeX
    tex_path = os.path.join(output_dir, "method_aggregation.tex")
    col_fmt = ">{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}X"
    headers = ["\\textbf{Category}", "\\textbf{Papers}"]
    header_row = " & ".join(headers) + r" \\"

    # Convert [Bibkey] → \cite{Bibkey}
    data_rows = []
    for _, row in grouped.iterrows():
        cat = escape_latex_cell(row["Category"])
        bibkeys = row["Paper"]
        bibkeys_clean = [b.strip("[] ") for b in bibkeys.split(";")]
        bibkey_latex = ", ".join(f"\\cite{{{b}}}" for b in bibkeys_clean)
        data_rows.append(f"{cat} & {bibkey_latex} \\\\")

    latex_lines = [
        r"\begin{table}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        f"\\begin{{tabularx}}{{\\textwidth}}{{{col_fmt}}}",
        r"\toprule",
        f"{header_row}",
        r"\midrule",
        *("  " + row for row in data_rows),
        r"\bottomrule",
        r"\end{tabularx}",
        r"\caption{Grouped papers by " + escape_latex_cell(focus_aspect) + r" category.}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ]

    # Short description paragraph (before the table)
    desc_text = await generate_table_description(
        table=grouped,
        label=label,
        subsection_title=cur["subsection_title"],
        description=cur["subsection_description"],
        llm=llm_service,
    )

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(desc_text + "\n\n")
        f.write("\n".join(latex_lines))

    return grouped, {"md": md_path, "csv": csv_path, "tex": tex_path}, focus_aspect, caption, label


# ===============================================================
# Schema (aspect) generation for standard tables
# ===============================================================
async def generate_schema(cur, papers, llm, state) -> List[str]:
    """
    Choose the most informative comparison aspects (columns) for the table.

    Uses:
      - Subsection title/description
      - Previously written text for this subsection
      - Titles and abstracts of selected papers

    Returns:
        A list of aspect names (strings).
    """
    # 1) Prior written content (if any)
    section = cur["section_title"]
    subsection = cur["subsection_title"]
    tag = f"{section}::{subsection}"
    written = state.get("subsection_contents", {})
    prior_text = written.get(tag, {}).get("content", "")
    if prior_text:
        prior_text = prior_text.strip()

    # 2) Combine paper titles + abstracts as context
    papers_section = "\n".join(
        f"Paper {i + 1}. {r['title']} — {r['abstract']}" for i, r in papers.iterrows()
    )

    # 3) Ask LLM for schema (aspects)
    template = load_prompt("table/schema_generation")
    prompt = template.format(
        topic=cur.get("subsection_title", ""),
        topic_description=cur.get("subsection_description", ""),
        num_papers=len(papers),
        papers_section=papers_section,
        prior_text=prior_text,
        M=5,
    )

    response = await call_llm(llm, prompt, mode="json")
    parsed = parse_json(response)

    return list(parsed["selected_aspects"].keys())



# ===============================================================
# Value extraction (RAG + reranker), with simple quality filtering
# ===============================================================
async def extract_values(
    papers,
    aspects,
    vs,
    emb,
    llm,
    reranker,
    query_mode,
    top_k_aspect=8,
    top_k_final=3,
    show_snippet_preview: bool = False,
):
    """
    Extract per-paper aspect values by:
      - Building a query from (aspect + title/abstract) per `query_mode`.
      - Retrieving top_k_aspect chunks filtered by the same bibkey.
      - Reranking chunks; keeping top_k_final.
      - Asking LLM to extract the value from RAG snippets.

    After extraction, papers with too many 'Not stated' cells are filtered out.
    Returns:
        List[dict]: rows in the form {'bibkey', 'aspect', 'value'}.
    """
    def build_query(row, aspect):
        if query_mode == "aspect_only":
            return f"Details about {aspect}"
        elif query_mode == "aspect+title":
            return f"{aspect} in paper titled: {row['title']}"
        elif query_mode == "aspect+abstract":
            return f"{aspect}. Abstract: {row['abstract'][:300]}"
        elif query_mode == "aspect+title+abstract":
            return f"{aspect}. Title: {row['title']}. Abstract: {row['abstract'][:300]}"
        else:
            raise ValueError(f"Unknown query_mode: {query_mode}")

    template = load_prompt("table/value_extraction")
    rows: List[Dict] = []

    for _, row in papers.iterrows():
        bibkey = row["bibkey"]
        for aspect in aspects:
            query = build_query(row, aspect)
            q_emb = emb.embed_query(query)
            docs = vs.similarity_search_by_vector(q_emb, k=top_k_aspect, filter={"bibkey": bibkey})
            if not docs:
                continue

            # Rerank
            pairs = [(query, doc.page_content) for doc in docs]
            scores = await asyncio.to_thread(reranker.predict, pairs, batch_size=32)
            scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
            top_docs = [doc for doc, _ in scored_docs[:top_k_final]]

            if show_snippet_preview:
                print(f"\n[bibkey: {bibkey}] Aspect: {aspect}")
                print(f"Query: {query}")
                for i, doc in enumerate(top_docs):
                    print(f"  Snippet {i + 1}: {doc.page_content[:200]}...\n")

            snips_text = "\n".join(f"{i + 1}. {doc.page_content}" for i, doc in enumerate(top_docs))
            prompt = template.format(aspect=aspect, bibkey=bibkey, rag_snippets=snips_text, abstract=row["abstract"])
            resp = await call_llm(llm, prompt, mode="json")
            val = parse_json(resp).get("answer", "Not stated")
            rows.append({"bibkey": bibkey, "aspect": aspect, "value": val})

    # --- Light filtering: drop papers with >3 "Not stated"
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["bibkey"]].append(row)

    filtered_rows: List[Dict] = []
    for bibkey, rows_for_paper in grouped.items():
        not_stated_count = sum(1 for r in rows_for_paper if r.get("value", "").strip().lower() == "not stated")
        total = len(rows_for_paper)
        # print(f"[Filter] {bibkey}: {not_stated_count}/{total} Not stated")
        if not_stated_count > 3:
            print(f"Skipping paper {bibkey} due to too many 'Not stated'")
        else:
            filtered_rows.extend(rows_for_paper)

    if not filtered_rows:
        return []

    return filtered_rows


# ===============================================================
# Caption generation
# ===============================================================
async def generate_caption(table_md: str, num_papers: int, aspects: list, llm):
    """
    Generate a concise LaTeX caption and a label based on:
      - A Markdown preview of the table,
      - The number of papers,
      - The selected aspects.

    Returns:
        (caption: str, label: str)
    """
    prompt = load_prompt("table/caption_generation").format(
        num_papers=num_papers,
        aspect_list=", ".join(aspects),
        table_md=table_md,
    )
    raw = await call_llm(llm, prompt, mode="text")

    caption = raw.strip().strip('"').rstrip(".") + "."
    slug = re.sub(r"[^a-z0-9_]", "", caption.lower().replace(" ", "_"))
    label = f"tab:{slug}"
    return caption, label


# ===============================================================
# Cell value refinement (shorten to concise phrases)
# ===============================================================
async def refine_values(rows, llm):
    """
    Shorten extracted values for table readability (≤ 8 words per cell).
    """
    for row in rows:
        prompt = (
            "System: You are a concise table-cell summarizer.\n"
            f"User:\nThe raw answer is: “{row['value']}”.\n"
            "Please convert it into a short phrase (≤8 words)."
        )
        resp = await call_llm(llm, prompt, mode="json")
        row["value"] = parse_json(resp).get("answer", row["value"])


# ===============================================================
# LaTeX helpers and final export
# ===============================================================
def escape_latex_cell(cell: str) -> str:
    """Escape LaTeX-sensitive characters in a table cell."""
    return (
        str(cell)
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("~", "\\textasciitilde{}")
        .replace("^", "\\textasciicircum{}")
    )


async def export_outputs(
    rows,
    output_dir,
    papers=None,
    aspects=None,
    caption="Literature Review Table",
    label="tab:litreview",
    llm=None,
    cur=None,  # for subsection title + description
):
    """
    Export the final table to Markdown, CSV, and LaTeX formats.

    Steps:
      - Convert list of {bibkey, aspect, value} to a wide pivoted DataFrame.
      - Optionally generate a short textual description (LLM).
      - Save CSV and Markdown.
      - Render a LaTeX tabularx table using citations for bibkeys.

    Returns:
        (table_df, md_path, csv_path, tex_path)
    """
    # Convert rows → DataFrame (long format)
    df = pd.DataFrame(rows)

    # Pivot to wide table: rows=bibkey, columns=aspects
    table = df.pivot_table(index="bibkey", columns="aspect", values="value", aggfunc="first").reset_index()

    # Optional description using LLM
    description_text = None
    if llm and cur:
        try:
            description_text = await generate_table_description(
                table=table,
                label=label,
                subsection_title=cur.get("subsection_title", ""),
                description=cur.get("subsection_description", ""),
                llm=llm,
            )
        except Exception as e:
            print("Failed to generate table description:", e)

    # Ensure output directory
    os.makedirs(output_dir, exist_ok=True)

    # --- CSV ---
    csv_path = os.path.join(output_dir, "literature_review_table.csv")
    table.to_csv(csv_path, index=False)

    # --- Markdown ---
    md_path = os.path.join(output_dir, "literature_review_table.md")
    table.to_markdown(md_path, index=False)

    # --- LaTeX ---
    ncols = len(table.columns)
    col_fmt = "l" + ">{\\raggedright\\arraybackslash}X" * (ncols - 1)

    headers = [f"\\textbf{{{escape_latex_cell(c)}}}" for c in table.columns]
    header_row = " & ".join(headers) + r" \\"

    data_rows = []
    for _, r in table.iterrows():
        cells = []
        for c in table.columns:
            val = r[c]
            if c == "bibkey":
                # bibkey is rendered as a citation
                cells.append(f"\\cite{{{val}}}")
            else:
                cells.append(escape_latex_cell(val))
        data_rows.append(" & ".join(cells) + r" \\")

    latex_lines = [
        r"\begin{table}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.1}",
        f"\\begin{{tabularx}}{{\\textwidth}}{{{col_fmt}}}",
        r"\toprule",
        f"  {header_row}",
        r"\midrule",
        *("  " + row for row in data_rows),
        r"\bottomrule",
        r"\end{tabularx}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ]

    tex_path = os.path.join(output_dir, "literature_review_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        if description_text:
            # Prepend optional description paragraph
            f.write(description_text.strip().rstrip(".") + ".\n\n")
        f.write("\n".join(latex_lines))

    return table, md_path, csv_path, tex_path
