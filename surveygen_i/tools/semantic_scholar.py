from functools import lru_cache

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

from surveygen_i.tools.match_citations import _random_headers
from surveygen_i.tools.llm_service import LlmService
from tenacity import retry, retry_if_exception_type, stop_never, wait_random_exponential
from typing import List, Dict
import re
import requests
import time


def extract_bibkey(bibtex: str) -> str:
    match = re.search(r"@\w+\{([^,]+),", bibtex)
    return match.group(1) if match else ""

class SemanticScholarSearch:
    def __init__(self, log_func=None):
        self.log = log_func or (lambda thought, obs: None)

    def search_papers(self, keyword, start_year=2022, end_year=2025, limit=50):
        fields = "paperId,title,url,openAccessPdf,externalIds,authors,citationCount,abstract,referenceCount,year,venue,publicationTypes,fieldsOfStudy,citationStyles"
        url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={keyword}&fields={fields}&limit={limit}"

        wait_time = 1
        max_wait_time = 60

        while True:
            response = requests.get(url)

            if response.status_code == 200:
                data = response.json()

                if "data" not in data or not data["data"]:
                    self.log("No Results", f"0 papers found for keyword '{keyword}'")
                    return []

                papers = []
                for paper in data["data"]:
                    year = paper.get("year") or 0
                    if start_year <= year <= end_year:
                        pdf_url = self.extract_pdf_url(paper)

                        bibtex = (paper.get("citationStyles") or {}).get("bibtex", "")
                        bibkey = extract_bibkey(bibtex)

                        papers.append({
                            "paperId": paper.get("paperId", "No ID"),
                            "title": paper.get("title", "No Title"),
                            "abstract": paper.get("abstract", "No Abstract"),
                            "authors": paper.get("authors", []),
                            "citationCount": paper.get("citationCount", 0),
                            "referenceCount": paper.get("referenceCount", 0),
                            "year": year,
                            "url": paper.get("url", "No Link"),
                            "venue": paper.get("venue", "Unknown Venue"),
                            "publicationTypes": paper.get("publicationTypes", []),
                            "fieldsOfStudy": paper.get("fieldsOfStudy", []),
                            "pdf": pdf_url or "No PDF",
                            "bibtex": bibtex,
                            "bibkey": bibkey
                        })

                self.log("Papers Retrieved", f"{len(papers)} for keyword '{keyword}'")
                return papers

            elif response.status_code == 429 or response.status_code == 504 or response.status_code == 500 :
                time.sleep(wait_time)
                wait_time = min(wait_time, max_wait_time)
            else:
                self.log("API Error", f"Status {response.status_code}: {response.text}")
                return []

    def extract_pdf_url(self, paper):
        if not paper:
            return ""

        external = paper.get("externalIds")
        if external and isinstance(external, dict):
            arxiv_id = external.get("ArXiv")
            if arxiv_id:
                return f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        pdf = paper.get("openAccessPdf")
        if pdf and isinstance(pdf, dict):
            pdf_url = pdf.get("url")
            if pdf_url:
                return pdf_url

        if external and isinstance(external, dict):
            doi = external.get("DOI")
            if doi:
                return f"https://doi.org/{doi}"

        return ""


class CitationAnalysis:
    def __init__(self):
        self.base_url = "https://api.semanticscholar.org/graph/v1/paper"

    def extract_pdf_url(self, paper):
        if not paper:
            return ""
        pdf = paper.get("openAccessPdf")
        if isinstance(pdf, dict) and pdf.get("url"):
            return pdf["url"]

        external = paper.get("externalIds")
        if isinstance(external, dict):
            arxiv_id = external.get("ArXiv")
            if arxiv_id:
                return f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            doi = external.get("DOI")
            if doi:
                return f"https://doi.org/{doi}"

        return ""


    @retry(
        retry=retry_if_exception_type((requests.exceptions.RequestException, ValueError)),
        stop=stop_never,
        wait=wait_random_exponential(min=1, max=2)
    )
    def fetch_papers_by_ids(self, ids: List[str], fields: str, headers) -> Dict[str, dict]:
        """
        Fetch metadata (e.g., abstract) for a list of paper IDs using Semantic Scholar bulk API.
        Will retry indefinitely on request failures.
        """

        url = "https://api.semanticscholar.org/graph/v1/paper/batch"
        results = {}

        for i in range(0, len(ids), 50):  # API batch limit is 100, we use 50 for safety
            batch_ids = ids[i:i + 50]
            payload = {"ids": batch_ids}
            params = {"fields": fields}

            response = requests.post(url, headers=headers, params=params, json=payload, timeout=15)
            if response.status_code != 200:
                raise requests.exceptions.RequestException(f"Failed with status {response.status_code}")
            data = response.json()

            for paper in data:
                if not paper:
                    print(f"Warning: null paper returned in batch fetch: {batch_ids}")
                    continue
                pid = paper.get("paperId")
                if pid:
                    results[pid] = paper

            time.sleep(0.5)  # polite pause between batches

        return results

    @retry(
        retry=retry_if_exception_type((requests.exceptions.RequestException)),
        stop=stop_never,
        wait=wait_random_exponential(min=1, max=2)
    )
    def get_citations(self, paper_id, start_year=2022, end_year=2025):


        fields = "paperId,title,url,openAccessPdf,externalIds,authors,citationCount,abstract,referenceCount,year,venue,publicationTypes,fieldsOfStudy,citationStyles"
        url = f"{self.base_url}/{paper_id}/citations?fields={fields}"
        headers = _random_headers()
        response = requests.get(url, headers=headers)
        data = response.json()
        if not isinstance(data, dict) or not data.get("data"):
            return []
        raw_citations = [paper.get("citingPaper") for paper in data.get("data", []) if paper.get("citingPaper")]
        missing_abstracts = [ref["paperId"] for ref in raw_citations if not ref.get("abstract")]

        # === Step 1: use batch API to fill missing abstracts ===
        batch_refs = self.fetch_papers_by_ids(missing_abstracts, fields, headers)


        citations = []
        for cited_paper in raw_citations:
            paper_id = cited_paper.get("paperId")
            if not cited_paper.get("abstract") and paper_id in batch_refs:
                cited_paper = batch_refs[paper_id]  # use enriched info

            year = cited_paper.get("year") or 0
            if start_year <= year <= end_year:
                bibtex = (cited_paper.get("citationStyles") or {}).get("bibtex", "")
                bibkey = extract_bibkey(bibtex)

                citations.append({
                    "paperId": paper_id or "No ID",
                    "title": cited_paper.get("title", "No Title"),
                    "abstract": cited_paper.get("abstract", "No Abstract"),
                    "authors": cited_paper.get("authors", []),
                    "referenceCount": cited_paper.get("referenceCount", 0),
                    "citationCount": cited_paper.get("citationCount", 0),
                    "year": year,
                    "url": cited_paper.get("url", "No Link"),
                    "venue": cited_paper.get("venue", "Unknown Venue"),
                    "publicationTypes": cited_paper.get("publicationTypes", []),
                    "fieldsOfStudy": cited_paper.get("fieldsOfStudy", []),
                    "pdf": self.extract_pdf_url(cited_paper) or "No PDF",
                    "bibtex": bibtex,
                    "bibkey": bibkey
                })

        return citations

    @retry(
        retry=retry_if_exception_type((requests.exceptions.RequestException)),
        stop=stop_never,
        wait=wait_random_exponential(min=1, max=2)
    )
    def get_references(self, paper_id: str, start_year=2022, end_year=2025) -> List[Dict]:

        url = f"{self.base_url}/{paper_id}/references"
        fields = "paperId,title,url,openAccessPdf,externalIds,authors,citationCount,abstract,referenceCount,year,venue,publicationTypes,fieldsOfStudy,citationStyles"
        params = {"fields": fields}
        headers = _random_headers()

        response = requests.get(url, headers = headers,params=params)
        if response.status_code != 200:
            raise requests.exceptions.RequestException(f"Bad response: {response.status_code}")
        data = response.json()
        if not isinstance(data, dict) or not data.get("data"):
            return []
        raw_refs = [paper.get("citedPaper") for paper in data.get("data", []) if paper.get("citedPaper")]
        missing_ids = [r["paperId"] for r in raw_refs if not r.get("abstract") and r.get("paperId")]

        # === Step 1: fetch missing abstracts via batch API ===
        batch_refs = self.fetch_papers_by_ids(missing_ids, fields, headers)


        # === Step 2: Build output ===
        enriched_refs = []
        recovered = 0

        for paper in raw_refs:
            pid = paper.get("paperId")
            if not paper.get("abstract") and pid in batch_refs:
                enriched = batch_refs[pid]
                paper["abstract"] = enriched.get("abstract", "")
                # Optional: enrich other fields too
                if not paper.get("title"):
                    paper["title"] = enriched.get("title", "")
                recovered += 1

            year = paper.get("year") or 0
            if start_year <= year <= end_year:
                bibtex = (paper.get("citationStyles") or {}).get("bibtex", "")
                bibkey = extract_bibkey(bibtex)

                enriched_refs.append({
                    "paperId": pid or "No ID",
                    "title": paper.get("title", "No Title"),
                    "abstract": paper.get("abstract", "No Abstract"),
                    "authors": paper.get("authors", []),
                    "referenceCount": paper.get("referenceCount", 0),
                    "citationCount": paper.get("citationCount", 0),
                    "year": year,
                    "url": paper.get("url", "No Link"),
                    "venue": paper.get("venue", "Unknown Venue"),
                    "publicationTypes": paper.get("publicationTypes", []),
                    "fieldsOfStudy": paper.get("fieldsOfStudy", []),
                    "pdf": self.extract_pdf_url(paper) or "No PDF",
                    "bibtex": bibtex,
                    "bibkey": bibkey
                })


        return enriched_refs





@lru_cache(maxsize=10000)
def encode_text_cached(text: str, model):
    return model.encode(text, convert_to_tensor=True, normalize_embeddings=True,batch_size=128)

class SemanticSearch:
    def __init__(self, log_func=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer('all-mpnet-base-v2', device=self.device)
        self.log = log_func or (lambda thought, obs: None)

    def compute_similarity(self, query, papers):
        query_embedding = self.model.encode(query, convert_to_tensor=True, normalize_embeddings=True)

        paper_texts = [p.get("abstract", p["title"]) if p.get("abstract") else p["title"] for p in papers]
        paper_texts = [text if text else "" for text in paper_texts]

        valid_pairs = [(p, t) for p, t in zip(papers, paper_texts) if t.strip()]
        if not valid_pairs:
            self.log("SemanticSearch", "No valid papers with content.")
            return []

        valid_papers, valid_texts = zip(*valid_pairs)

        paper_embeddings = self.model.encode(
            list(valid_texts),
            convert_to_tensor=True,
            normalize_embeddings=True,
            batch_size=64
        )

        scores = util.pytorch_cos_sim(query_embedding, paper_embeddings).squeeze(0)

        return [
            {
                "paperId": paper.get("paperId", "No ID"),
                "title": paper.get("title", "No Title"),
                "abstract": paper.get("abstract", "No Abstract"),
                "authors": paper.get("authors", []),
                "referenceCount": paper.get("referenceCount", 0),
                "citationCount": paper.get("citationCount", 0),
                "year": paper.get("year", 0),
                "url": paper.get("url", "No Link"),
                "venue": paper.get("venue", "Unknown Venue"),
                "publicationTypes": paper.get("publicationTypes", []),
                "fieldsOfStudy": paper.get("fieldsOfStudy", []),
                "pdf": paper.get("pdf") or "No PDF",
                "bibtex": paper.get("bibtex", ""),
                "bibkey": paper.get("bibkey", ""),
                "score": score.item()
            }
            for paper, score in zip(valid_papers, scores)
        ]


class AdvancedBasicSearch:
    def __init__(self, llm_service: LlmService, keywords, start_year=2022, end_year=2025, limit=50, expand_limit=10, log_func=None):
        self.llm_service = llm_service
        self.semantic_search = SemanticSearch(log_func=log_func)
        self.keywords = keywords
        self.scholar_search = SemanticScholarSearch(log_func=log_func)
        self.citation_analysis = CitationAnalysis()
        self.start_year = start_year
        self.expand_limit = expand_limit
        self.end_year = end_year
        self.limit = limit
        self.log = log_func or (lambda thought, obs: None)

    def search(self, topic, explanation):
        topic_text = topic + explanation
        new_results = []
        for keyword in self.keywords:
            new_results.extend(self.scholar_search.search_papers(keyword, self.start_year, self.end_year, self.limit))

        new_results = self.remove_duplicates(new_results)
        self.log("Step", f"Deduplicated papers: {len(new_results)} unique entries")

        filtered_results = self.semantic_search.compute_similarity(topic_text, new_results)

        score_thresholds = [0.5,0.4, 0.3, 0.2, 0.1, 0.0]

        relevant_papers = []
        for threshold in score_thresholds:
            relevant_papers = [p for p in filtered_results if p["score"] >= threshold]
            if len(relevant_papers) > 0:
                self.log("Step", f"Found {len(relevant_papers)} relevant papers with score >= {threshold}")
                break

        if len(relevant_papers) == 0:
            self.log("Step", "No relevant papers found even with the lowest threshold.")



        expanded_papers = self.expand_with_citations(relevant_papers, self.start_year, self.end_year, self.expand_limit)
        for paper in filtered_results:
            paper["_checked"] = True

        filtered_results.extend(expanded_papers)
        self.log("Step", f"After citation expansion: {len(filtered_results)} total papers")

        filtered_results = self.remove_duplicates(filtered_results)
        self.log("Step", f"After re-deduplication: {len(filtered_results)} papers")

        filtered_results = [
            paper for paper in filtered_results
            if isinstance(paper.get("title"), str) and paper["title"].strip()
            and isinstance(paper.get("abstract"), str) and paper["abstract"].strip()
        ]
        self.log("Step", f"Papers with valid title and abstract: {len(filtered_results)}")

        new_papers = [p for p in filtered_results if not p.get("_checked", False)]
        if new_papers:
            new_similarities = self.semantic_search.compute_similarity(topic_text, new_papers)
            self.log("Step", f"Recomputed similarities for {len(new_similarities)} expanded papers")

            filtered_results = [p for p in filtered_results if p.get("_checked", False)] + new_similarities



        final_filtered_results = []
        for threshold in score_thresholds:
            final_filtered_results = [p for p in filtered_results if p["score"] >= threshold]
            if len(final_filtered_results) > 0:
                self.log("Step", f"Found {len(final_filtered_results)} relevant papers with score >= {threshold}")
                break

        if len(final_filtered_results) == 0:
            self.log("Step", "No relevant papers found even with the lowest threshold.")

        return self.remove_duplicates(final_filtered_results)

    def expand_with_citations(self, papers, start_year, end_year, expand_limit):
        expanded_papers = []
        if len(papers) < expand_limit:
            expand_limit = len(papers)
        top_papers = sorted(papers, key=lambda x: x["score"], reverse=True)[:expand_limit]
        for paper in top_papers:
            citations = self.citation_analysis.get_citations(paper["paperId"], start_year, end_year)
            references = self.citation_analysis.get_references(paper["paperId"], start_year, end_year)
            expanded_papers.extend(citations + references)
        return expanded_papers

    def remove_duplicates(self, papers):
        unique_papers = {}
        for paper in papers:
            key = (paper["title"], paper["paperId"])
            if key not in unique_papers:
                unique_papers[key] = paper
        return list(unique_papers.values())

    def save_to_csv(self, papers, filename="search_results.csv"):
        df = pd.DataFrame(papers)
        df.to_csv(filename, index=False, encoding="utf-8")





def search_semantic_sholar(llm_service: LlmService, keywords, start_year, end_year, limit, expand_limit, topic, explanation):
    search_engine = AdvancedBasicSearch(llm_service,keywords, start_year, end_year, limit, expand_limit)
    results = search_engine.search(topic,explanation)
    search_engine.save_to_csv(results, "csvs/metadata_semantic_scholar.csv")




