from __future__ import annotations

from typing import Any, TypedDict


class IndexState(TypedDict, total=False):
    """State for the ingest → embed indexing pipeline."""

    transcript_glob: str
    base_dir: str
    default_meeting_type: str
    force_full_reindex: bool
    chunks: list[str]
    metadatas: list[dict]
    purge_sources: list[str]
    manifest_files: dict[str, dict[str, str]]
    collection_name: str
    persist_directory: str
    index_message: str


class QAState(TypedDict, total=False):
    """State for retrieve → reason → output."""

    user_question: str
    collection_name: str
    persist_directory: str
    top_k: int
    mmr_fetch_k: int
    mmr_lambda: float
    filter_recent_days: int | None
    retrieved_chunks: list[str]
    retrieved_metadata: list[dict[str, Any]]
    retrieved_context: str
    llm_raw: str
    ceo_answer: str
    suggested_next_steps: str
    final_answer: str
