import aiofiles

import re

from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.match_citations import enrich_and_download_all_citations

from surveygen_i.tools.log_utils import log_step
from typing import Tuple

from typing import List, Dict, Optional
from langchain.schema import Document
import asyncio
from tqdm.asyncio import tqdm_asyncio
import os


async def save_unique_bibtex(papers, filename):
    seen = set()

    if os.path.exists(filename):
        async with aiofiles.open(filename, "r", encoding="utf-8") as f:
            content = await f.read()
            existing_keys = re.findall(r"@\w+\{([^,]+),", content)
            seen.update(existing_keys)

    async with aiofiles.open(filename, "a", encoding="utf-8") as f:
        for p in papers:
            bib = p.get("bibtex", "").strip()
            key = p.get("bibkey", "").strip()
            # print("saved bibtex for", bib)
            if bib and key and key not in seen:
                await f.write("\n" + bib + "\n\n")
                seen.add(key)





from surveygen_i.tools.json_utils import parse_json_list


async def check_citation_traceworthiness(llm_service,subsection_title, subsection_description, doc: Document):
    prompt_template = load_prompt("writing/citation_trace/traceworthiness_check")
    filled_prompt = prompt_template.format(
        subsection_title=subsection_title,
        subsection_description=subsection_description,
        content=doc.page_content
    )
    # print(doc.page_content)
    response = await call_llm(llm_service, filled_prompt)
    # print(response)

    # response should be a list of dicts like:
    # [{"marker": "(Ge et al., 2023)", "traceworthy": true, "reason": "This is a secondary citation..."}, ...]
    return parse_json_list(response)




async def process_citation(
    citation,
    query,
    parent_doc,
    embedding,
    reranker,
    llm_service,
    subsection_title,
    subsection_description,

) -> Tuple[Optional[Document], str]:
    marker = citation["marker"]
    bibkey = citation.get("bibkey", "")
    abstract = citation.get("abstract", "")
    title = citation.get("title", "")

    if not citation.get("abstract") or citation["abstract"].startswith("["):
        return None, f"Skipped marker {marker} due to empty or invalid text."

    '''
    # Step 2: Ask whether to cite
    prompt_template = load_prompt("writing/citation_trace/should_cite_traced_paper")
    prompt_filled = prompt_template.format(
        subsection_title=subsection_title,
        subsection_description=subsection_description,
        resolved_title=title,
        resolved_abstract=abstract,
        original_snippet=parent_doc.page_content
    )
    decision_resp = await call_llm(llm_service, prompt_filled)
    decision = parse_json(decision_resp)
    should_cite = decision.get("should_cite", False)
    if not decision.get("should_cite", False):
        return None, ""
    reasoning = f"{marker} → **Decision:** {should_cite}. **BIBKEY:** {bibkey}. **Title:** {title}. \n **Reasoning:** "
    reasoning += decision.get("reason", "No reason provided.")
    '''
    reasoning = f"{marker} in RAG Snippet → **Traced BIBKEY:** {bibkey}. **Title:** {title}. **Abstract:** {abstract}"


    # Step 3: Return citation document
    primary_doc = Document(
        page_content=abstract,
        metadata={
            "marker": marker,
            "bibkey": bibkey,
            "title": title,
            "resolved_from": parent_doc.metadata.get("bibkey"),
            "pdf_path": citation.get("pdf_path"),
            "paperId": citation.get("paperId"),
            "abstract": abstract
        }
    )
    return primary_doc, reasoning


async def process_all_docs_serial(
    sub_docs: List[Document],
    query: str,
    subsection_title,
    subsection_description,
    embedding,
    reranker,
    llm_service,
    state=None,
    key: Optional[str] = None,
) -> List[Dict]:

    log_step(state, f"ProcessAllDocs::{key}",
            f"Total documents to process: {len(sub_docs)}", "")

    results = []

    for doc in tqdm_asyncio(sub_docs, desc="Enriching RAG Citations (serial)"):
        title = doc.metadata.get("title", "Untitled")


        traceworthiness = await check_citation_traceworthiness(llm_service, subsection_title, subsection_description, doc)


        if not isinstance(traceworthiness, list) or not all(isinstance(entry, dict) for entry in traceworthiness):
            traceworthy_markers = []
        else:
            traceworthy_markers = [entry["marker"] for entry in traceworthiness if entry.get("traceworthy") is True]

        if not traceworthy_markers:
            results.append({
                "original_doc": doc,
                "resolved_primary_docs": [],
                "reasoning_steps": [f"Skipped — no traceworthy markers"]
            })
            continue

        rag_text = "\n\n".join(traceworthy_markers)
        pdf_path  = doc.metadata.get("pdf_path")
        paper_id  = doc.metadata.get("paperId")

        enriched_citations = await enrich_and_download_all_citations(
            rag_text=rag_text,
            pdf_path=pdf_path,
            paper_id=paper_id,
            llm_service=llm_service,
            save_dir=os.path.join(state["output_base_dir"], "ref_pdfs"),
            state=state,
            key=key
        )


        acm_dir = os.path.join(state["output_base_dir"], "acm")

        await save_unique_bibtex(
            enriched_citations,
            os.path.join(acm_dir, "references_master.bib")
        )

        resolved_primary_docs = []
        reasoning_steps       = []

        for citation in enriched_citations:
            primary_doc, reasoning = await process_citation(
                citation=citation,
                query=query,
                parent_doc=doc,
                embedding=embedding,
                reranker=reranker,
                llm_service=llm_service,
                subsection_title=subsection_title,
                subsection_description=subsection_description,

            )

            reasoning_steps.append(reasoning)
            if primary_doc:
                resolved_primary_docs.append(primary_doc)

        results.append({
            "original_doc": doc,
            "resolved_primary_docs": resolved_primary_docs,
            "reasoning_steps": reasoning_steps,
        })

    log_step(state, f"ProcessAllDocs::{key}",
             f"All documents processed",
             f"Total results: {len(results)}")
    return results


async def process_single_doc(
    doc: Document,
    query: str,
    subsection_title: str,
    subsection_description: str,
    embedding,
    reranker,
    llm_service,
    state,
    key: Optional[str]
) -> Dict:

    traceworthiness = await check_citation_traceworthiness(
        llm_service, subsection_title, subsection_description, doc
    )

    if not isinstance(traceworthiness, list) or not all(isinstance(entry, dict) for entry in traceworthiness):
        traceworthy_markers = []
    else:
        traceworthy_markers = [entry["marker"] for entry in traceworthiness if entry.get("traceworthy") is True]

    if not traceworthy_markers:
        return {
            "original_doc": doc,
            "resolved_primary_docs": [],
            "reasoning_steps": [f"Skipped — no traceworthy markers"]
        }

    rag_text = "\n\n".join(traceworthy_markers)
    pdf_path = doc.metadata.get("pdf_path")
    paper_id = doc.metadata.get("paperId")

    enriched_citations = await enrich_and_download_all_citations(
        rag_text=rag_text,
        pdf_path=pdf_path,
        paper_id=paper_id,
        llm_service=llm_service,
        save_dir=os.path.join(state["output_base_dir"], "ref_pdfs"),
        state=state,
        key=key
    )

    sem = asyncio.Semaphore(20)

    async def sem_process_citation(citation):
        async with sem:
            return await process_citation(
                citation=citation,
                query=query,
                parent_doc=doc,
                embedding=embedding,
                reranker=reranker,
                llm_service=llm_service,
                subsection_title=subsection_title,
                subsection_description=subsection_description,
            )

    citation_tasks = [sem_process_citation(citation) for citation in enriched_citations]
    citation_results = await asyncio.gather(*citation_tasks)

    resolved_primary_docs = []
    reasoning_steps = []

    for primary_doc, reasoning in citation_results:
        reasoning_steps.append(reasoning)
        if primary_doc:
            resolved_primary_docs.append(primary_doc)

    return {
        "original_doc": doc,
        "resolved_primary_docs": resolved_primary_docs,
        "reasoning_steps": reasoning_steps,
        "citations": enriched_citations
    }




async def process_all_docs_parallel(
    sub_docs: List[Document],
    query: str,
    subsection_title,
    subsection_description,
    embedding,
    reranker,
    llm_service,
    state=None,
    key: Optional[str] = None,
) -> List[Dict]:

    log_step(state, f"ProcessAllDocs::{key}",
             f"Total documents to process: {len(sub_docs)}", "")

    sem = asyncio.Semaphore(10)

    async def sem_task(doc):
        async with sem:
            return await process_single_doc(
                doc, query, subsection_title, subsection_description,
                embedding, reranker, llm_service, state, key
            )

    tasks = [sem_task(doc) for doc in sub_docs]
    results = await tqdm_asyncio.gather(*tasks, desc="Enriching RAG Citations (parallel)")

    acm_dir = os.path.join(state["output_base_dir"], "acm")
    all_citations = sum([r.get("citations", []) for r in results], [])
    await save_unique_bibtex(all_citations, os.path.join(acm_dir, "references_master.bib"))

    for r in results:
        r.pop("citations", None)

    log_step(state, f"ProcessAllDocs::{key}",
             f"All documents processed (parallel)",
             f"Total results: {len(results)}")
    return results
