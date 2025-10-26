import asyncio
import os

import aiohttp
import requests
from typing import Optional, Dict
from tenacity import retry, retry_if_exception_type, wait_random

from surveygen_i.tools.match_citations import _random_headers, extract_title_guess
from surveygen_i.tools.paper_download import PDFDownloader
from surveygen_i.tools.semantic_scholar import extract_bibkey
from surveygen_i.tools.extract_text_from_pdf import extract_text_from_pdf


########## find paper from the paper title #######
@retry(
    wait=wait_random(min=1, max=3),
    retry=retry_if_exception_type(Exception),
    reraise=True
)
def query_semantic_scholar_by_title(title: str):
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    fields = "paperId,title,url,openAccessPdf,externalIds,authors,citationCount,abstract,referenceCount,year,venue,publicationTypes,fieldsOfStudy,citationStyles"

    params = {
        "query": title,
        "limit": 5,
        "fields": fields
    }

    response = requests.get(url, params=params, headers=_random_headers(), timeout=15)

    if response.status_code == 429:
        raise Exception("Rate limited (429), will retry...")

    if response.status_code != 200:
        print("Failed to query Semantic Scholar:", response.status_code)
        return []

    return response.json().get("data", [])




########### FROM REFERENCE TEXT TO FULL PAPER TEXT #########################
async def resolve_reference_and_download_paper(
    reference_text: str,
    save_dir: str = "ref_pdfs",
    llm_service: Optional[object] = None,
    local_only: bool = False
) -> Optional[Dict[str, str]]:
    """
    Resolve a reference string → get metadata via Semantic Scholar,
    download the corresponding PDF (if possible), and extract its text content.
    
    If `local_only` is True, it will only use local PDF files (no title extraction, API call, or download).
    """

    downloader = PDFDownloader(save_dir=save_dir)

    # First: Try to use reference_text as filename (manual override or legacy cache)
    ref_filename = downloader.safe_filename(reference_text)
    ref_filepath = os.path.join(save_dir, ref_filename)
    if os.path.exists(ref_filepath):
        print("📄 Found PDF via reference_text. Using local file, skipping network.")
        text = extract_text_from_pdf(ref_filepath)
        return {
            "title": reference_text,
            "pdf_path": ref_filepath,
            "text": text,
            "bibtex": "",
            "bibkey": "",
            "source": "local"
        }

    # local_only mode: skip all network-based logic
    if local_only:
        print(f"Local-only mode: No matching file for '{reference_text}', skipping.")
        return None

    # Step 1: Title guessing
    if llm_service:
        candidate_title = extract_title_guess(reference_text, llm_service=llm_service)
    else:
        candidate_title = reference_text

    print("Candidate title:", candidate_title)
    if not candidate_title:
        return None

    # Second: Try using candidate_title as filename
    cand_filename = downloader.safe_filename(candidate_title)
    cand_filepath = os.path.join(save_dir, cand_filename)
    if os.path.exists(cand_filepath):
        print("📄 PDF from candidate_title exists. Using local file, skipping network.")
        text = extract_text_from_pdf(cand_filepath)
        return {
            "title": candidate_title,
            "pdf_path": cand_filepath,
            "text": text,
            "bibtex": "",
            "bibkey": "",
            "source": "local"
        }

    # Step 2: Query Semantic Scholar
    results = query_semantic_scholar_by_title(candidate_title)
    if not results:
        return None

    # Step 3: Find matching title
    selected = None
    for r in results:
        if candidate_title.lower() in r.get("title", "").lower():
            selected = r
            break
    if not selected:
        print("No matching paper found.")
        return None

    # Step 4: Determine PDF URL
    pdf_url = selected.get("openAccessPdf", {}).get("url")
    if not pdf_url:
        arxiv_id = selected.get("externalIds", {}).get("ArXiv")
        if arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        else:
            pdf_url = selected.get("url")

    # Step 5: Download PDF
    async with aiohttp.ClientSession(headers=downloader._random_headers()) as session:
        if "arxiv.org" in pdf_url:
            arxiv_id = downloader.extract_arxiv_id(pdf_url)
            success = await downloader.download_arxiv_pdf(session, arxiv_id, cand_filepath)
        elif "ieeexplore.ieee.org" in pdf_url:
            success = await downloader.download_ieee(session, pdf_url, cand_filepath)
        else:
            success = await downloader.download_generic(session, pdf_url, cand_filepath)

    # Step 6: BibTeX info
    bibtex = (selected.get("citationStyles") or {}).get("bibtex", "")
    bibkey = extract_bibkey(bibtex)

    # Step 7: Fallback if failed
    if not success or not os.path.exists(cand_filepath):
        print("PDF download failed. Falling back to abstract.")
        return {
            **selected,
            "pdf_path": "",
            "text": None,
            "bibtex": bibtex,
            "bibkey": bibkey
        }

    # Step 8: Extract text
    text = extract_text_from_pdf(cand_filepath)
    return {
        **selected,
        "pdf_path": cand_filepath,
        "text": text,
        "bibtex": bibtex,
        "bibkey": bibkey
    }





if __name__ == "__main__":
    ref_text = "Faster Image2Video Generation: A Closer Look at CLIP Image Embedding's Impact on Spatio-Temporal Cross-Attentions"


    async def test():
        result = await resolve_reference_and_download_paper(ref_text)
        if result:
            # print("Metadata keys:", list(result.keys()))
            # print("PDF path:", result["pdf_path"])
            # print("Preview text:", result["text"][:300])
            # print("abstract:", result.get("abstract"))
            print("full text:", result["text"])


    asyncio.run(test())


