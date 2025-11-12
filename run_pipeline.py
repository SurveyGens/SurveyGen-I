import asyncio
import json
import uuid
import os
import shutil
import argparse

from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings

from surveygen_i.graph.pipeline_graph import build_graph
from surveygen_i.graph.state import PaperPipelineState
from surveygen_i.tools.llm_service import LlmServiceAsync


# -----------------------
# Helpers
# -----------------------
def load_config(path: str = "./config.json"):
    """Load pipeline configuration from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_output_dirs(base_dir: str) -> str:
    """
    Prepare output directory structure. Clears and recreates:
    csvs, pdfs, writing, vectorstores, tables, debug
    Also copies the ACM LaTeX template into the output dir.
    """
    folders = ["csvs", "pdfs", "writing", "vectorstores", "tables", "debug"]
    for folder in folders:
        path = os.path.join(base_dir, folder)
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path, exist_ok=True)

    acm_src_dir = "acm"
    acm_dst_dir = os.path.join(base_dir, "acm")
    if os.path.exists(acm_dst_dir):
        shutil.rmtree(acm_dst_dir)
    shutil.copytree(acm_src_dir, acm_dst_dir)
    return base_dir


# -----------------------
# CLI Parser
# -----------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="SurveyGen-I: Single-run academic survey generation pipeline."
    )

    parser.add_argument("--config", type=str, default="./config.json",
                        help="Path to config.json (default: ./config.json)")
    parser.add_argument("--topic", type=str, help="Override research topic from config.json")
    parser.add_argument("--explanation", type=str, help="Override topic explanation/description")
    parser.add_argument("--output", type=str, help="Custom output directory (default: from config.json)")

    parser.add_argument("--no-trace", action="store_true", help="Disable citation tracing")
    parser.add_argument("--no-update", action="store_true", help="Disable dynamic outline update")

    return parser.parse_args()


# -----------------------
# Core (single-run)
# -----------------------
async def main():
    """
    Single-run pipeline:
      - Reads topic & settings from config.json
      - Optionally overridden by CLI args
      - Builds graph and executes once
      - Exports outputs into output_base_dir
    """
    # 1) Parse CLI args
    args = parse_args()

    # 2) Load config and apply overrides
    config = load_config(args.config)

    if args.topic:
        config["research_topic"] = args.topic
    if args.explanation:
        config["explanation"] = args.explanation
    if args.output:
        config["output_base_dir"] = args.output

    # Handle toggles
    if args.no_trace:
        config["citation_trace"] = False
    if args.no_update:
        config["enable_outline_update"] = False
    arxiv_only = config.get("paper_search", {}).get("arxiv_only", False)

    output_base_dir = prepare_output_dirs(config["output_base_dir"])

    # 3) Initialize services
    llm = LlmServiceAsync(
        api_key=config["llm_service"]["api_key"],
        model=config["llm_service"].get("model", "gpt-4o-mini-2024-07-18"),
    )
    embedding_cfg = config.get("embedding", {})
    embedding = HuggingFaceEmbeddings(
        model_name=embedding_cfg.get("model_name", "BAAI/bge-small-en-v1.5"),
        model_kwargs={"device": embedding_cfg.get("device", "cpu")},
        encode_kwargs={"normalize_embeddings": embedding_cfg.get("normalize_embeddings", True)},
    )
    reranker = CrossEncoder(config["reranker"].get("model_name", "BAAI/bge-reranker-large"))

    # 4) Build initial state from (possibly overridden) config
    state: PaperPipelineState = {
        "research_topic": config["research_topic"],
        "explanation": config.get("explanation", ""),
        "openai_api_key": config["llm_service"]["api_key"],
        "start_year": config["paper_search"]["start_year"],
        "end_year": config["paper_search"]["end_year"],
        "paper_limit_per_keyword": config["paper_search"].get("paper_limit_per_keyword", 30),
        "expand_top_n_papers": config["paper_search"].get("expand_top_n_papers", 10),
        "text_column": "abstract",
        "id_column": "paperId",
        "output_base_dir": output_base_dir,
        "citation_trace": config.get("citation_trace", True),
        "enable_outline_update": config.get("enable_outline_update", True),
        "arxiv_only": arxiv_only,
    }

    # 5) Build graph
    graph = build_graph(llm, embedding, reranker)

    # 6) Execute once
    thread_id = uuid.uuid4()
    thread_config = {
        "recursion_limit": 100000,
        "configurable": {"thread_id": str(thread_id)},
    }

    print(
        "[SurveyGen-I] Running single topic\n"
        f"  - research_topic: {state['research_topic']}\n"
        f"  - citation_trace: {state['citation_trace']}\n"
        f"  - enable_outline_update: {state['enable_outline_update']}\n"
        f"  - arxiv_only: {state['arxiv_only']}\n"
        f"  - output_base_dir: {state['output_base_dir']}"
    )

    async for _ in graph.astream(state, config=thread_config):
        pass

    print("[SurveyGen-I] ✅ Done.")


if __name__ == "__main__":
    asyncio.run(main())
