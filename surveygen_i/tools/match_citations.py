import random
from typing import Optional

from surveygen_i.tools.extract_text_from_pdf import extract_text_from_pdf

from surveygen_i.tools.paper_download import _USER_AGENTS
from surveygen_i.tools.extract_title_from_reference import normalize_ligatures, extract_title_guess
import re
from typing import List, Dict


def extract_bibliography_section(full_text: str) -> str:
    """
    Attempts to extract the bibliography/references section from the full text.
    Returns the last 25000 chars as fallback.
    """
    match = re.search(r"\n\s*(References|Bibliography)\s*\n", full_text, re.IGNORECASE)
    if match:
        return full_text[match.end():]
    return full_text[-25000:]  # Fallback if section not found

def build_reference_map(full_text: str) -> Dict[str, str]:
    """
    Extracts all references of the form [1] ... from the full text.
    Handles multi-line references and cases where the [n] is on its own line.
    """
    ref_map = {}
    lines = full_text.splitlines()

    pattern_head = re.compile(r"^\s*\[(\d{1,3})\]\s*$")       # Line is just [1]
    pattern_inline = re.compile(r"^\s*\[(\d{1,3})\]\s+(.*)$") # Line starts with [1] text...

    current_key = None
    current_val = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        match_inline = pattern_inline.match(line)
        match_head = pattern_head.match(line)

        if match_inline:
            if current_key and current_val:
                ref_map[current_key] = " ".join(current_val).strip()
            current_key = f"[{match_inline.group(1)}]"
            current_val = [match_inline.group(2)]
        elif match_head:
            if current_key and current_val:
                ref_map[current_key] = " ".join(current_val).strip()
            current_key = f"[{match_head.group(1)}]"
            current_val = []  # value comes from the next line(s)
        elif current_key:
            current_val.append(line)

    if current_key and current_val:
        ref_map[current_key] = " ".join(current_val).strip()

    return ref_map
def extract_bibkey(bibtex: str) -> str:
    match = re.search(r"@\w+\{([^,]+),", bibtex)
    return match.group(1) if match else ""

def _random_headers():
    headers = {
        "User-Agent": random.choice(_USER_AGENTS),
        "Accept-Language": random.choice(["en-US,en;q=0.9", "en-GB,en;q=0.8"]),
        "Accept-Encoding": "gzip, deflate, br",
        "Accept": random.choice([
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "application/json,text/plain,*/*"
        ]),
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-User": "?1",
        "Sec-Fetch-Dest": "document"
    }
    return headers




from tenacity import retry, stop_never, wait_random_exponential, retry_if_exception_type
import requests

@retry(
    retry=retry_if_exception_type((requests.exceptions.RequestException, requests.exceptions.Timeout)),
    stop=stop_never,
    wait=wait_random_exponential(min=1, max=2)
)
def get_with_retry(url, headers, params=None, timeout=15):
    response = requests.get(url, headers=headers, params=params, timeout=timeout)
    if response.status_code != 200:
        raise requests.exceptions.RequestException(f"Bad GET response: {response.status_code}")
    return response.json()

@retry(
    retry=retry_if_exception_type((requests.exceptions.RequestException, requests.exceptions.Timeout)),
    stop=stop_never,
    wait=wait_random_exponential(min=1, max=2)
)
def post_with_retry(url, headers, params=None, json=None, timeout=15):
    response = requests.post(url, headers=headers, params=params, json=json, timeout=timeout)
    if response.status_code != 200:
        raise requests.exceptions.RequestException(f"Bad POST response: {response.status_code}")
    return response.json()


def get_references(paper_id: str) -> List[Dict]:
    url = f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}/references"
    fields = "paperId,title,url,openAccessPdf,externalIds,authors,citationCount,abstract,referenceCount,year,venue,publicationTypes,fieldsOfStudy,citationStyles"
    headers = _random_headers()
    params = {"fields": fields}

    data = get_with_retry(url, headers=headers, params=params)
    if not isinstance(data, dict) or not data.get("data"):
        return []
    refs = []
    ids_missing_abstract = []

    for ref in data.get("data", []):
        cited = ref.get("citedPaper", {})
        if not cited:
            continue
        if not cited.get("abstract") and cited.get("paperId"):
            ids_missing_abstract.append(cited["paperId"])
        refs.append(cited)

    abstract_map = {}

    if ids_missing_abstract:
        # print(f"{len(ids_missing_abstract)} references missing abstract — fetching via batch API...")
        bulk_url = "https://api.semanticscholar.org/graph/v1/paper/batch"
        for i in range(0, len(ids_missing_abstract), 50):
            batch_ids = ids_missing_abstract[i:i + 50]
            payload = {"ids": batch_ids}
            batch_params = {"fields": "paperId,abstract"}
            try:
                bulk_data = post_with_retry(bulk_url, headers=headers, params=batch_params, json=payload)
                for paper in bulk_data:
                    pid = paper.get("paperId")
                    abstract = paper.get("abstract")
                    if pid and abstract:
                        abstract_map[pid] = abstract
            except Exception as e:
                print(f"Batch retry failed permanently for IDs: {batch_ids}")
                continue

    filled, still_missing = 0, 0
    for r in refs:
        pid = r.get("paperId")
        if not r.get("abstract"):
            if pid in abstract_map:
                r["abstract"] = abstract_map[pid]
                filled += 1
            else:
                still_missing += 1

    # print(f"Filled {filled} abstracts via batch API. Still missing: {still_missing}")
    return refs





def build_author_year_map(references: List[Dict]) -> Dict[str, List[Dict]]:
    ref_map = {}
    for ref in references:
        authors = ref.get("authors", [])
        year = ref.get("year")
        if not authors or not year:
            continue
        key = f"{authors[0].get('name', '').split()[-1].lower()}{year}"
        ref_map.setdefault(key, []).append(ref)
    return ref_map


def normalize_author_year_marker(reference_text: str) -> Optional[str]:
    match = re.search(r"([A-Z][a-zA-Z\-']+)(?:\s+et al\.)?,\s*(\d{4}[a-z]?)", reference_text)
    if match:
        return f"{match.group(1).lower()}{match.group(2)}"
    return None

import unicodedata

def clean_text(txt: str) -> str:
    txt = unicodedata.normalize("NFKD", txt)
    txt = txt.replace("\u00AD", "")
    txt = txt.replace("\n", " ")
    return txt


def match_author_year_citations(rag_text: str, reference_map: Dict[str, List[Dict]]) -> List[Dict]:
    seen = set()
    results = []
    rag_text = clean_text(rag_text)


    citation_blocks = re.findall(r'\(([^()]+?)\)', rag_text) + re.findall(r'\[([^\[\]]+?)\]', rag_text)

    for block in citation_blocks:
        parts = re.findall(r'([A-Z][a-zA-Z\-\'\.]+)(?:\s+et al\.|\s+and\s+[A-Z].+|\s+&\s+[A-Z].+)?[, ]*\s*(\d{4}[a-z]?)', block)

        for author_raw, year in parts:
            if not author_raw or not year:
                continue

            author_tokens = author_raw.strip().split()
            author_name = re.sub(r'\.', '', author_tokens[0]) if author_tokens else ""
            author_name = author_name.strip().lower()
            year = year.strip()

            key = f"{author_name}{year}"
            marker = f"({author_name.title()} et al., {year})"

            if marker in seen:
                continue
            seen.add(marker)

            matched_refs = reference_map.get(key, [])
            for ref in matched_refs:
                results.append({
                    "marker": marker,
                    "reference_text": f"{ref['authors'][0]['name']} et al., {ref['year']}. {ref.get('title', '')}"
                })
    return results








def match_numeric_citations(rag_text: str, pdf_path: str) -> List[Dict]:
    full_text = extract_text_from_pdf(pdf_path)
    bib_text = extract_bibliography_section(full_text)
    numeric_map = build_reference_map(bib_text)

    results = []
    seen = set()

    clean_text = re.sub(r"\s+", " ", rag_text)

    bracket_blocks = re.findall(r'\[(.*?)\]', clean_text)


    for block in bracket_blocks:
        parts = re.split(r'\s*,\s*', block.strip())

        for part in parts:
            part = part.strip()

            if re.match(r'^\d{1,4}\s*[-–]\s*\d{1,4}$', part):
                start_str, end_str = re.split(r'[-–]', part)
                start, end = int(start_str), int(end_str)
                for i in range(start, end + 1):
                    marker = f"[{i}]"
                    if marker in seen:
                        continue
                    seen.add(marker)
                    if marker in numeric_map:
                        results.append({
                            "marker": marker,
                            "reference_text": numeric_map[marker]
                        })

            elif re.match(r'^\d{1,4}$', part):
                marker = f"[{part}]"
                if marker in seen:
                    continue
                seen.add(marker)
                if marker in numeric_map:
                    results.append({
                        "marker": marker,
                        "reference_text": numeric_map[marker]
                    })


    return results



def normalize_title(text: str) -> str:
    text = normalize_ligatures(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return text.strip()


async def match_reference_url_from_semantic_scholar(
    matched_citations: List[Dict],
    references: List[Dict],
    llm_service
) -> List[Dict]:
    enriched = []
    ref_titles = [
        ((ref.get("title") or "").lower(), ref)
        for ref in references if ref.get("title")
    ]

    ref_map = build_author_year_map(references)

    for citation in matched_citations:
        ref_text = citation.get("reference_text", "")
        guess_title = await extract_title_guess(ref_text,llm_service)
        guess_norm = normalize_title(guess_title)

        best_match = None

        import difflib

        # Step 1: collect similarity scores
        title_scores = []
        for ref_title, ref in ref_titles:
            s2_norm = normalize_title(ref_title)
            ratio = difflib.SequenceMatcher(None, guess_norm, s2_norm).ratio()
            title_scores.append((ref, ratio))

        # Step 2: sort and filter by threshold
        title_scores.sort(key=lambda x: x[1], reverse=True)
        if title_scores:
            # print(f"Matching score: {title_scores[0][1]:.2f} for: {guess_title}")
            if title_scores[0][1] >= 0.4:
                best_match = title_scores[0][0]


        # Fallback: try author-year match
        if not best_match:
            key = normalize_author_year_marker(ref_text)
            if key in ref_map:
                best_match = ref_map[key][0]


        # Append enriched or fallback
        if best_match:
            enriched.append({
                **citation,
                "title": best_match.get("title"),
                "year": best_match.get("year"),
                "authors": [a["name"] for a in best_match.get("authors", [])],
                "url": best_match.get("url"),
                "pdf_url": (best_match.get("openAccessPdf") or {}).get("url", ""),
                "paperId": best_match.get("paperId"),
                "citationStyles": best_match.get("citationStyles"),
                "externalIds": best_match.get("externalIds"),
                "abstract": best_match.get("abstract"),
            })
        else:
            enriched.append(citation)

    return enriched


from surveygen_i.tools.log_utils import log_step


async def enrich_and_download_all_citations(
    rag_text: str,
    pdf_path: Optional[str],
    paper_id: Optional[str],
    llm_service,
    save_dir: str = "ref_pdfs",
    state=None,
    key=None
) -> List[Dict]:

    references = get_references(paper_id) if paper_id else []
    author_year_map = build_author_year_map(references)
    matches_ay = match_author_year_citations(rag_text, author_year_map)

    matches_numeric = []
    if pdf_path:
        full_text = extract_text_from_pdf(pdf_path)
        if full_text:
            matches_numeric = match_numeric_citations(rag_text, pdf_path)
        else:
            if state and key:
                log_step(state, f"ProcessDoc::{key}", "Skipping numeric citation matching due to unreadable PDF", pdf_path)

    matches = matches_ay + matches_numeric

    enriched = await match_reference_url_from_semantic_scholar(matches, references, llm_service)


    for item in enriched:

        item["bibtex"] = (item.get("citationStyles") or {}).get("bibtex", "")
        item["bibkey"] = extract_bibkey(item["bibtex"])

    return enriched





