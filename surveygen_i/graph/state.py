from typing import List, Dict, Any, TypedDict, Annotated
import operator


class PaperPipelineState(TypedDict, total=False):
    """
    Shared state definition for the entire academic survey generation pipeline.

    Each node in the LangGraph pipeline reads and updates fields within this
    state dictionary. Fields use `Annotated[..., operator.or_]` for concurrent-safe
    merging when multiple nodes write to the same key (e.g., during parallel writing).
    """

    # === 1. User Input ===
    research_topic: str                     # The main research topic provided by the user
    explanation: str                        # A short description or goal for the survey
    openai_api_key: str                     # API key for OpenAI (if needed per node)
    arxiv_only: bool                        # Whether to only download PDFs from arXiv

    # === 2. Search and Preprocessing Results ===
    keyword_sets: Annotated[Dict[str, List[str]], operator.or_]
    """Generated keyword lists per topic or subsection."""

    filtered_sets: Annotated[Dict[str, List[Dict[str, Any]]], operator.or_]
    """Filtered paper metadata sets after search and relevance scoring."""

    vectorstore_paths: Annotated[Dict[str, str], operator.or_]
    """Mapping of search tags (e.g., subsection names) to built vectorstore paths."""

    dispatched_index_set: Annotated[set[int], operator.or_]
    """Indices of subsections already dispatched for writing."""

    updated_index_set: Annotated[set[int], operator.or_]
    """Indices of subsections updated after outline or writing changes."""

    preprocessed_subsections: Annotated[set[int], operator.or_]
    """Tracks which subsections have finished preprocessing/search."""

    # === 3. Search Configuration ===
    start_year: int                         # Minimum publication year
    end_year: int                           # Maximum publication year
    paper_limit_per_keyword: int            # Limit per keyword search
    expand_top_n_papers: int                # Number of top papers to expand via related works
    text_column: str                        # Column name used for textual retrieval
    id_column: str                          # Column name for paper ID
    output_base_dir: str                    # Root directory for all generated outputs
    abstract: str                           # Current paper abstract being processed (if any)
    title: str                              # Current paper title being processed (if any)
    citation_trace: bool                    # Whether citation tracing is enabled
    preprocessing_dispatched: bool          # Whether preprocessing has been triggered

    # === 4. Categorization & Outline Update ===
    enable_outline_update: bool             # Whether dynamic outline update is enabled
    generated_tables: Annotated[Dict[str, Dict[str, Any]], operator.or_]
    """Generated tables for subsections (e.g., method aggregation, review tables)."""

    outline_update_needed: bool             # Flag for whether outline needs regeneration

    # === 5. Outline and Structure ===
    survey_outline: Dict[str, Any]          # The full hierarchical survey outline (sections → subsections)
    subsections: List[Dict[str, str]]       # Flat list of subsections with titles/descriptions

    # === 6. Writing Planning ===
    writing_plan: List[Dict[str, Any]]      # Ordered list describing writing order and dependencies
    structure_trace_graph: Dict[str, List[str]]
    """Graph of structural dependencies between subsections (used for contextual writing)."""

    soft_structure_dependencies: Dict[str, List[str]]
    """Optional weaker dependency graph for soft contextual memory."""

    # === 7. Writing Execution ===
    subsection_contents: Annotated[Dict[str, Dict[str, str]], operator.or_]
    """Final written contents per subsection (title → {text, metadata})."""

    new_subsection_contents: Annotated[Dict[str, Dict[str, str]], operator.or_]
    """Recently written or updated subsection contents."""

    rag_contexts: Annotated[Dict[str, str], operator.or_]
    """RAG (retrieval-augmented generation) contexts used for each subsection."""

    # === 8. Postprocessing and Refinement ===
    logic_conflict: List[Dict[str, Any]]    # List of detected logical conflicts across sections
    style_issues: List[Dict[str, Any]]      # Style issues (redundancy, tone, etc.)
    term_glossary: List[Dict[str, Any]]     # Collected glossary of technical terms
    structure_figures: List[Dict[str, Any]] # Generated structure/relationship figures
    survey_overview_figure: Dict[str, Any]  # High-level overview figure for the full survey
