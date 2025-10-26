import os
from typing import List, Dict, Optional

from langgraph.types import Command, Send
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from surveygen_i.tools.extract_text_from_pdf import extract_text_from_pdf_without_references
from surveygen_i.tools.log_utils import log_step


# ===============================================================
# Vectorstore Builder Node (routing + orchestration)
# ===============================================================
def build_vectorstore_node(state: dict, embeddings):
    """
    Orchestrate vectorstore construction for either:
      - Global context (no current_subsection), or
      - The current subsection during writing.

    Behavior:
      - Determines the correct tag ("global::global" or "subsection::<Section>::<Subsection>").
      - Looks up filtered records from state["filtered_sets"][tag].
      - If no records, skip and route forward.
      - Otherwise, builds vectorstore and stores its path in state["vectorstore_paths"][tag].
      - Sends control back to WritingController (subsection) or OutlineGeneration (global).

    Side effects:
      - Updates state["vectorstore_paths"][tag] on success.
      - Uses log_step for progress logging if available.
    """
    cur = state.get("current_subsection")

    if cur:
        section_title = cur.get("section_title", "")
        subsection_title = cur.get("subsection_title", "")
        source_id = f"{section_title}::{subsection_title}"
        tag = f"subsection::{source_id}"
    else:
        tag = "global::global"

    filtered_sets = state.get("filtered_sets", {})
    records = filtered_sets.get(tag, [])

    if not records:
        print(f"[VectorstoreBuilder] Skipping vectorstore for {tag} — no filtered records found.")
        if cur:
            # No vectorstore to build; continue the writing flow
            return Send("WritingController", {"current_subsection": cur, **state})
        else:
            # Global stage: proceed to outline generation
            return Command(goto="OutlineGeneration", update=state)

    # Ensure vectorstore_paths exists in state
    state.setdefault("vectorstore_paths", {})

    # Build vectorstore from filtered records
    vs_path = build_vectorstore_from_records(
        records=records,
        save_path=os.path.join(state["output_base_dir"], "vectorstores"),
        tag=tag,
        embeddings=embeddings,
        log_state=state,
    )

    # Record path if successfully created
    if vs_path:
        state["vectorstore_paths"][tag] = vs_path

    # Route forward based on scope
    if cur:
        return Send("WritingController", {"current_subsection": cur, **state})
    else:
        return Command(goto="OutlineGeneration", update=state)


# ===============================================================
# Core Builder: records → Documents → Chunks → FAISS save
# ===============================================================
def build_vectorstore_from_records(
    records: List[Dict],
    save_path: str,
    tag: str,
    embeddings,
    log_state=None,
) -> Optional[str]:
    """
    Construct and persist a FAISS vectorstore from paper records.

    Args:
        records: List of paper dicts. A record may contain:
                 - 'file_path': local PDF path (preferred parsing source)
                 - 'text': pre-parsed text (optional fallback)
                 - 'abstract': used if no PDF or text is available
                 - metadata fields: 'title', 'bibkey', 'paperId', 'url', etc.
        save_path: Base directory where the vectorstore folder is created.
        tag: Logical tag to namespace this vectorstore (used in folder name).
        embeddings: LangChain-compatible embedding function/model.
        log_state: Optional pipeline state for logging via log_step.

    Returns:
        Path to the saved vectorstore directory (str), or None if no documents.
    """
    documents: List[Document] = []
    vs_dir = os.path.join(save_path, tag.replace("::", "__"))

    if not records:
        log_step(log_state, f"VectorstoreBuilder::{tag}", "No records found", "Skipping vectorstore")
        return None

    log_step(
        log_state,
        f"VectorstoreBuilder::{tag}",
        "Starting vectorstore construction",
        f"{len(records)} papers",
    )

    # Build a list of LangChain Documents from records
    for record in records:
        title = record.get("title", "Untitled")
        abstract = record.get("abstract", "")
        bibkey = record.get("bibkey", "")
        pdf_path = record.get("file_path")
        text = record.get("text")  # Optional pre-parsed text
        source_tag = record.get("__source_tag", tag)
        url = record.get("url", "")
        relevance_score = record.get("hybrid_score", "")

        # Prefer PDF text; fallback to provided text; then to abstract
        if not text:
            if pdf_path and isinstance(pdf_path, str) and os.path.exists(pdf_path):
                text = extract_text_from_pdf_without_references(pdf_path)
                if not text or text.startswith("Failed"):
                    log_step(
                        log_state,
                        f"VectorstoreBuilder::{tag}",
                        f"Failed to parse PDF: {title}",
                        text,
                    )
                    text = abstract
            else:
                text = abstract

        # Only add non-empty documents
        if text and text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "title": title,
                        "bibkey": bibkey,
                        "abstract": abstract,
                        "relevance_score": relevance_score,
                        "url": url,
                        "source_tag": source_tag,
                        "source": title,
                        "paperId": record.get("paperId", ""),
                        "pdf_path": pdf_path or "",
                    },
                )
            )

    if not documents:
        log_step(log_state, f"VectorstoreBuilder::{tag}", "Skipped", "No valid documents to process")
        return None

    # Chunk the documents for retrieval robustness
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    log_step(
        log_state,
        f"VectorstoreBuilder::{tag}",
        "Split documents into chunks",
        f"{len(chunks)} chunks",
    )

    # Build and persist FAISS vectorstore
    os.makedirs(vs_dir, exist_ok=True)
    vectorstore = FAISS.from_documents(chunks, embedding=embeddings)
    vectorstore.save_local(vs_dir)

    log_step(log_state, f"VectorstoreBuilder::{tag}", "Vectorstore saved", vs_dir)
    return vs_dir
