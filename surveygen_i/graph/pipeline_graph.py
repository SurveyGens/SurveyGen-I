from __future__ import annotations

import functools
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph

from surveygen_i.graph.state import PaperPipelineState

# Preprocessing
from surveygen_i.nodes.preprocessing.search_node import search_node
from surveygen_i.nodes.preprocessing.build_vectorstore_node import build_vectorstore_node

# Outline
from surveygen_i.nodes.outline.outline_generation_nodes import (
    outline_generation_node,
    outline_generation_node_ablation,  # kept exported
)
from surveygen_i.nodes.outline.refine_outline_node import refine_outline_node
from surveygen_i.nodes.outline.update_outline_dynamically import update_outline_dynamically

# Writing plan & control
from surveygen_i.nodes.writing_plan_controller.writing_plan_node import writing_plan_node

from surveygen_i.nodes.writing_plan_controller.writing_controller_node import (
    writing_controller_node,
    writing_router_node,
)

# Writing & tables
from surveygen_i.nodes.writing.write_subsection_rag_node import write_subsection_node
from surveygen_i.nodes.table_generation.table_generation_node import bulk_generate_tables_node

# Post-processing
from surveygen_i.nodes.postprocessing.global_refinement_node import global_consistency_pipeline_node
from surveygen_i.nodes.postprocessing.export_final_survey_node import export_final_survey_node
from surveygen_i.nodes.postprocessing.generate_figures_node import generate_structure_figures_node


__all__ = [
    "build_graph",
    "outline_generation_node_ablation",
]


def build_graph(
    llm_service: Any,
    embedding: Any,
    reranker: Any,
):
    """Build and compile the survey-generation graph.

    Minimal, dependency-injected, and open-source friendly.
    """
    builder = StateGraph(PaperPipelineState)

    # Entry: global search
    builder.add_node("CombinedPreprocessing", functools.partial(search_node, llm_service=llm_service))
    builder.set_entry_point("CombinedPreprocessing")

    # Global vector store
    builder.add_node("BuildVectorstore", functools.partial(build_vectorstore_node, embeddings=embedding))

    # Outline
    builder.add_node("OutlineGeneration", functools.partial(outline_generation_node, llm_service=llm_service))
    builder.add_node("RefineOutline", functools.partial(refine_outline_node, llm_service=llm_service))
    builder.add_edge("OutlineGeneration", "RefineOutline")
    builder.add_node("UpdateOutline", functools.partial(update_outline_dynamically, llm_service=llm_service))

    # Writing plan

    builder.add_node("WritingPlan", functools.partial(writing_plan_node, llm_service=llm_service))
    builder.add_edge("RefineOutline", "WritingPlan")

    # Writing phase
    builder.add_node("WritingController", writing_controller_node)
    builder.add_node(
        "WriteSubsections",
        functools.partial(write_subsection_node, llm_service=llm_service, embedding=embedding, reranker=reranker),
    )
    builder.add_conditional_edges("WritingPlan", functools.partial(writing_router_node, llm_service=llm_service))

    # Tables
    builder.add_node(
        "GenerateTable",
        functools.partial(bulk_generate_tables_node, llm_service=llm_service, emb=embedding, reranker=reranker),
    )

    # Global refinement
    builder.add_node("FinalRefinement", functools.partial(global_consistency_pipeline_node, llm=llm_service))

    # Figures
    builder.add_node("FigureGeneration", functools.partial(generate_structure_figures_node, llm=llm_service))

    # Export
    builder.add_node("ExportFinalSurvey", functools.partial(export_final_survey_node, llm_service=llm_service))

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)
