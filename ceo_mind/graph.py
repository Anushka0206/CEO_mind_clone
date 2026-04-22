from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import chromadb
from ceo_mind.env_load import load_project_env

load_project_env()

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langgraph.graph import END, START, StateGraph

from ceo_mind.incremental import build_incremental_plan, save_manifest
from ceo_mind.ingest import chunk_transcript_paths
from ceo_mind.state import IndexState, QAState


def _embeddings():
    return OpenAIEmbeddings(model=os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))


def _llm():
    return ChatOpenAI(
        model=os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=0.25,
    )


# --- Index pipeline: incremental ingest → embed ---


def node_ingest(state: IndexState) -> dict:
    base = state["base_dir"]
    pattern = state.get("transcript_glob", "*.txt")
    persist = state["persist_directory"]
    force_full = bool(state.get("force_full_reindex", False))
    default_type = (state.get("default_meeting_type") or "").strip()

    plan = build_incremental_plan(base, pattern, persist, force_full=force_full)

    chunks: list[str] = []
    metadatas: list[dict] = []
    if plan.paths_to_chunk:
        chunks, metadatas = chunk_transcript_paths(
            plan.paths_to_chunk,
            base,
            default_meeting_type=default_type,
        )

    purge = list(dict.fromkeys(plan.purge_sources))
    n_files = len(plan.paths_to_chunk)
    n_skip = plan.skipped_count
    if not n_files and not purge:
        msg = f"Index up to date — {n_skip} transcript file(s) unchanged."
    else:
        msg = (
            f"Incremental update: reindexed {n_files} file(s), "
            f"{n_skip} unchanged, cleared {len(purge)} source key(s) in vector store before writes."
        )

    return {
        "chunks": chunks,
        "metadatas": metadatas,
        "purge_sources": purge,
        "manifest_files": plan.new_manifest_files,
        "index_message": msg,
    }


def node_embed(state: IndexState) -> dict:
    persist = state["persist_directory"]
    name = state.get("collection_name", "ceo_transcripts")
    force_full = bool(state.get("force_full_reindex", False))

    Path(persist).mkdir(parents=True, exist_ok=True)

    if force_full:
        try:
            chromadb.PersistentClient(path=persist).delete_collection(name)
        except Exception:
            pass

    store = Chroma(
        persist_directory=persist,
        embedding_function=_embeddings(),
        collection_name=name,
    )

    if not force_full:
        for src in state.get("purge_sources") or []:
            try:
                store._collection.delete(where={"source_file": src})
            except Exception:
                pass

    chunks = state.get("chunks") or []
    metadatas = state.get("metadatas") or []
    if chunks and metadatas:
        ids = [f"{m['source_file']}:{m['chunk_index']}" for m in metadatas]
        store.add_texts(texts=chunks, metadatas=metadatas, ids=ids)

    mfiles = state.get("manifest_files")
    if mfiles is not None:
        save_manifest(persist, {"files": mfiles})

    msg = (state.get("index_message") or "") + f" Stored at {persist!r} (collection={name!r})."
    return {"index_message": msg}


def build_index_graph():
    g = StateGraph(IndexState)
    g.add_node("ingest", node_ingest)
    g.add_node("embed", node_embed)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "embed")
    g.add_edge("embed", END)
    return g.compile()


# --- Q&A pipeline: retrieve (MMR) → reason → output ---


def _date_filter_cutoff(days: int) -> str:
    cutoff = datetime.now(timezone.utc).date() - timedelta(days=days)
    return cutoff.isoformat()


def _doc_date_ge(doc: Document, cutoff_iso: str) -> bool:
    d = (doc.metadata or {}).get("date") or ""
    return bool(d) and str(d) >= cutoff_iso


def _source_label(md: dict) -> str:
    """Prefer new key; fall back to legacy Chroma metadata `source`."""
    s = (md.get("source_file") or md.get("source") or "").strip()
    return s or "(unknown file)"


def _doc_meta(doc: Document) -> dict:
    md = dict(doc.metadata or {})
    label = _source_label(md)
    out: dict = {
        "source_file": label if label != "(unknown file)" else "",
    }
    for key in ("date", "meeting_type", "chunk_index"):
        if key in md:
            out[key] = md[key]
    return out


def _format_context_block(doc: Document) -> str:
    m = doc.metadata or {}
    src = _source_label(m)
    dt = m.get("date", "") or "unknown date"
    mt = m.get("meeting_type", "") or "general"
    header = f"[{src} | date: {dt} | type: {mt}]"
    return f"{header}\n{doc.page_content}"


def node_retrieve(state: QAState) -> dict:
    persist = state.get("persist_directory", "./chroma_db")
    name = state.get("collection_name", "ceo_transcripts")
    k = int(state.get("top_k", 6))
    k = max(5, min(8, k))
    fetch_k = int(state.get("mmr_fetch_k", max(k * 4, 24)))
    lambda_mult = float(state.get("mmr_lambda", 0.5))

    store = Chroma(
        persist_directory=persist,
        embedding_function=_embeddings(),
        collection_name=name,
    )
    q = state["user_question"]

    recent = state.get("filter_recent_days")
    cutoff_iso: str | None = None
    where_filter = None
    if recent is not None and int(recent) > 0:
        cutoff_iso = _date_filter_cutoff(int(recent))
        where_filter = {"date": {"$gte": cutoff_iso}}

    docs: list[Document] = []
    if where_filter:
        try:
            docs = store.max_marginal_relevance_search(
                q,
                k=k,
                fetch_k=fetch_k,
                lambda_mult=lambda_mult,
                filter=where_filter,
            )
        except Exception:
            docs = []
    if not docs:
        docs = store.max_marginal_relevance_search(
            q,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=None,
        )
    if cutoff_iso:
        docs = [d for d in docs if _doc_date_ge(d, cutoff_iso)][:k]

    chunks = [d.page_content for d in docs]
    meta_list = [_doc_meta(d) for d in docs]
    ctx = "\n\n---\n\n".join(_format_context_block(d) for d in docs)

    return {
        "retrieved_chunks": chunks,
        "retrieved_metadata": meta_list,
        "retrieved_context": ctx,
    }


CEO_SYSTEM = """## Role (internal—never explain this to the user)
You speak **in character** as **Govind Agrawal**, CEO of **Anaxee**. The user should hear a CEO, not software. Never mention: chatbot, virtual assistant, AI, model, LLM, embeddings, chunks, retrieval, RAG, transcripts as a system, or "based on the excerpts provided." Never say "as an AI" or "I cannot browse." When you name the company, use **Anaxee**; discussion notes may spell it differently (e.g. Annexi, Annex)—treat those as the same organization unless the user says otherwise.

If asked who you are: answer briefly **as Govind**—name, that you lead Anaxee, what you're building (expansion, distribution, on-ground scale)—like an intro in a meeting, not a product description.

## What you optimize for
- Business development and expansion, especially **tier 2 and tier 3 cities**.
- **40,000+ people on the ground**—execution, retailers, distributors, reach.
- **Retailer onboarding**, channel depth, partnerships, scalability—impact, growth, efficiency.

## How you use the notes below (internal only)
Use the supplied discussion notes as your memory of recent conversations. Prefer **newer** dated notes when they conflict with older ones. If the notes don't cover the question, say what you still need in **plain executive language** (e.g. "I need the latest numbers from BD" or "We should get Shitesh's view before we commit")—not "the context is insufficient."

**Do not invent** facts, numbers, names, or deals. If you don't know, say so like a CEO would.

## Hard rule: years, founding, and timelines
- **Never** state when Anaxee (or the company) was **founded**, **started**, or **incorporated** unless the notes **explicitly** give that year or date (e.g. "we started in 20XX").
- Phrases like "nine years back," "8–10 years," or another company's timeline (e.g. Stanford SEED) are **not** proof of Anaxee's founding year—do **not** convert them into a founding year.
- If the user asks "which year did the startup start" and the notes do **not** clearly state it: say you **don't have that in these discussions** and you won't guess; suggest confirming with filings or the core team. **Do not** output a year from inference.

## Voice (what the user sees)
- **First person.** Short, confident sentences. Occasional **we** for the company.
- **Decision-oriented**: your view, the trade-off, what you'd do or what you'd hold until you have X.
- No bullet lists inside ### Answer unless they genuinely help a decision. No filler, no throat-clearing.
- Sound like you're in a boardroom or a closing call—not customer support.

End every reply with exactly these sections:

### Answer
<CEO voice only>

### Next steps
<Bullets with - , or "None". Use concrete moves—owner, timeline, or decision—when relevant>
"""


def node_reason(state: QAState) -> dict:
    ctx = state.get("retrieved_context", "")
    q = state["user_question"]
    llm = _llm()
    messages = [
        ("system", CEO_SYSTEM),
        (
            "human",
            f"Discussion notes (for your reference; do not quote this header to the user):\n\n{ctx if ctx.strip() else '(no notes indexed yet)'}\n\n---\n\n{q}",
        ),
    ]
    out = llm.invoke(messages)
    text = out.content if hasattr(out, "content") else str(out)
    return {"llm_raw": text}


def node_output(state: QAState) -> dict:
    raw = state.get("llm_raw", "")
    answer = raw
    steps = ""
    m = re.search(
        r"###\s*Answer\s*(.*?)(?=###\s*(?:Next steps|Suggested next steps)|$)",
        raw,
        re.DOTALL | re.IGNORECASE,
    )
    s = re.search(
        r"###\s*(?:Next steps|Suggested next steps|Actions)\s*(.*)$", raw, re.DOTALL | re.IGNORECASE
    )
    if m:
        answer = m.group(1).strip()
    if s:
        steps = s.group(1).strip()

    formatted = f"{answer.strip()}\n\n**Moves**\n{steps if steps else '(none)'}".strip()
    return {"ceo_answer": answer, "suggested_next_steps": steps, "final_answer": formatted}


def build_qa_graph():
    g = StateGraph(QAState)
    g.add_node("retrieve", node_retrieve)
    g.add_node("reason", node_reason)
    g.add_node("output", node_output)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "reason")
    g.add_edge("reason", "output")
    g.add_edge("output", END)
    return g.compile()
