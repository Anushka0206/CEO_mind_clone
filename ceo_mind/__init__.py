"""LangGraph CEO virtual mind: transcript indexing and Q&A.

Heavy deps (LangChain, Chroma) load only when you import ``ceo_mind.graph`` or use the
lazy attributes below — so ``ceo_mind.env_load`` works without pulling in those packages.
"""

from __future__ import annotations

__all__ = ["build_index_graph", "build_qa_graph"]


def __getattr__(name: str):
    if name == "build_index_graph":
        from ceo_mind.graph import build_index_graph

        return build_index_graph
    if name == "build_qa_graph":
        from ceo_mind.graph import build_qa_graph

        return build_qa_graph
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
