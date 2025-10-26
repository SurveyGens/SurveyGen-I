from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
import asyncio
from langchain.schema import Document
from typing import Dict, List
from numpy import dot
from numpy.linalg import norm

def load_vectorstore(path: str, embedding) -> FAISS:
    try:
        return FAISS.load_local(path, embedding, allow_dangerous_deserialization=True)
    except Exception as e:
        print(f"Failed to load vectorstore from {path}: {e}")
        return None


async def get_combined_rag_context(query: str, vectorstore_paths: Dict[str, str], embedding, reranker, top_k_each: int = 30, top_k_final: int = 10) -> List[Document]:
    all_docs = []
    seen_keys = set()

    for tag, path in vectorstore_paths.items():
        vs = load_vectorstore(path, embedding)
        if not vs:
            continue
        try:
            results = vs.similarity_search(query, k=top_k_each)
        except Exception as e:
            print(f"Failed to search vectorstore {tag}: {e}")
            continue

        for doc in results:
            key = doc.metadata.get("bibkey") or doc.metadata.get("title")
            if key and key not in seen_keys:
                seen_keys.add(key)
                all_docs.append(doc)

    if not all_docs:
        print("No documents retrieved from any vectorstore.")
        return []

    return await rerank_results(query, all_docs, reranker, top_k=top_k_final)


async def rerank_results(query: str, docs: List[Document], reranker, top_k: int):
    pairs = [(query, doc.page_content) for doc in docs]

    scores = await asyncio.to_thread(reranker.predict, pairs, batch_size=32)
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored_docs[:top_k]]

def render_rag_context(documents: List[Document]) -> str:
    blocks = []

    for doc in documents:
        bibkey = doc.metadata.get("bibkey", "[Unknown Bibkey]")
        title = doc.metadata.get("title", "[Untitled]")
        abstract = doc.metadata.get("abstract", "").strip() or "[No abstract]"
        content = doc.page_content.strip()

        # Clean and reformat content
        cleaned_content = " ".join(content.split())
        quoted_content = "> " + cleaned_content.replace(". ", ".\n> ")

        block = (
            f"---\n"
            f"**[{bibkey}] {title}**\n\n"
            f"**Abstract:**\n{abstract}\n\n"
            f"**Paper Content (excerpt):**\n{quoted_content}\n"
            f"---"
        )
        blocks.append(block)

    return "\n\n".join(blocks)





def render_enriched_rag_context(
    results: List[Dict],
    include_reasoning: bool = True,
    include_abstract: bool = False,
    include_traced: bool = False
) -> str:
    blocks = []

    for result in results:
        orig_doc = result.get("original_doc")
        resolved_docs = result.get("resolved_primary_docs", [])
        reasoning_steps = result.get("reasoning_steps", [])

        if not orig_doc or not isinstance(orig_doc, Document):
            continue

        orig_bibkey = orig_doc.metadata.get("bibkey", "").strip()
        orig_title = orig_doc.metadata.get("title", "").strip()
        orig_snippet = orig_doc.page_content.strip().replace("\n", " ")

        if not orig_bibkey or not orig_snippet:
            continue

        block = [
            f"### Original Document: {orig_bibkey}\n",
            f"**Original Title**: {orig_title}\n",
            f"**Original Bibkey**: {orig_bibkey}\n",
        ]

        if include_abstract:
            raw_abstract = orig_doc.metadata.get("abstract")
            orig_abstract = raw_abstract.strip() if isinstance(raw_abstract, str) else ""
            if orig_abstract:
                block.append(f"**Abstract**: {orig_abstract}\n")

        if include_reasoning and reasoning_steps:
            block.append("**Reasoning Trace:**")
            block.extend([f"- {step.strip()}" for step in reasoning_steps if step.strip()])

        block.append(f"\n**RAG Snippet:**\n- {orig_snippet}")
        blocks.append("\n".join(block))

        if include_traced:
            for traced_doc in resolved_docs:
                if not isinstance(traced_doc, Document):
                    continue

                traced_bibkey = traced_doc.metadata.get("bibkey", "").strip()
                traced_title = traced_doc.metadata.get("title", "").strip()
                resolved_from = traced_doc.metadata.get("resolved_from", orig_bibkey)
                trace_marker = traced_doc.metadata.get("marker", "[UNKNOWN]")

                if not traced_bibkey:
                    continue

                traced_block = [
                    f"#### Traced Document: {traced_bibkey}\n",
                    f"**Title**: {traced_title}\n",
                    f"**BIBKEY**: {traced_bibkey}\n",
                    f"**Resolved From**: {resolved_from} via marker {trace_marker}\n"
                ]

                if include_abstract:
                    raw_abstract = traced_doc.metadata.get("abstract")
                    traced_abstract = raw_abstract.strip() if isinstance(raw_abstract, str) else ""
                    if traced_abstract:
                        traced_block.append(f"**Abstract**: {traced_abstract}\n")

                blocks.append("\n".join(traced_block))

    return "\n\n---\n\n".join(blocks) + "\n"





