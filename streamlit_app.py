"""Streamlit UI for the CEO virtual mind (LangGraph + Chroma)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Ensure project root is importable when launched with any cwd
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ceo_mind.env_load import load_project_env

load_project_env()

import streamlit as st

from ceo_mind.graph import build_index_graph, build_qa_graph


def _default_chroma_dir() -> Path:
    return PROJECT_ROOT / "chroma_db"


def sync_transcripts(
    transcript_dir: Path,
    chroma_dir: Path,
    collection: str,
    glob_pattern: str,
    *,
    force_full: bool,
    default_meeting_type: str,
) -> str:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    graph = build_index_graph()
    out = graph.invoke(
        {
            "base_dir": str(transcript_dir),
            "transcript_glob": glob_pattern,
            "persist_directory": str(chroma_dir),
            "collection_name": collection,
            "force_full_reindex": force_full,
            "default_meeting_type": default_meeting_type.strip(),
        }
    )
    return str(out.get("index_message", out))


def ask_ceo(
    question: str,
    chroma_dir: Path,
    collection: str,
    top_k: int,
    *,
    filter_recent_days: int | None,
) -> dict:
    graph = build_qa_graph()
    return graph.invoke(
        {
            "user_question": question,
            "persist_directory": str(chroma_dir),
            "collection_name": collection,
            "top_k": top_k,
            "filter_recent_days": filter_recent_days,
        }
    )


def main() -> None:
    st.set_page_config(
        page_title="Govind Agrawal · Anaxee",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.25rem; max-width: 900px; }
        div[data-testid="stExpander"] details summary p { font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    api_ok = bool(os.environ.get("OPENAI_API_KEY", "").strip())

    with st.sidebar:
        st.header("Settings")
        if not api_ok:
            st.error("Set `OPENAI_API_KEY` in `.env` (project folder) and restart.")
        else:
            st.success("OpenAI key loaded.")

        transcript_dir = st.text_input(
            "Transcript folder",
            value=str(PROJECT_ROOT),
            help="Directory containing *.txt meeting transcripts",
        )
        glob_pattern = st.text_input("File pattern", value="*.txt")

        chroma_dir = st.text_input(
            "Chroma database folder",
            value=str(_default_chroma_dir()),
        )
        collection = st.text_input("Collection name", value="ceo_transcripts")
        default_meeting_type = st.text_input(
            "Default meeting type (optional)",
            value="",
            help="Stored as metadata unless filename starts with board_, sales_, …",
        )

        top_k = st.slider("Chunks to retrieve (MMR)", min_value=5, max_value=8, value=6)
        recent_days = st.number_input(
            "Recent meetings only (days, 0 = off)",
            min_value=0,
            max_value=3650,
            value=0,
            help="Uses chunk metadata `date` (from filename). Chunks without a date are excluded when this is set.",
        )

        st.divider()
        st.subheader("Index (incremental)")
        force_full = st.checkbox(
            "Full rebuild (delete Chroma collection, re-embed everything)",
            value=False,
        )
        if st.button("Sync transcripts", type="primary", disabled=not api_ok):
            tdir = Path(transcript_dir)
            cdir = Path(chroma_dir)
            if not tdir.is_dir():
                st.error(f"Not a folder: {tdir}")
            else:
                with st.spinner("Scanning files, hashing, embedding new/changed transcripts…"):
                    try:
                        msg = sync_transcripts(
                            tdir,
                            cdir,
                            collection,
                            glob_pattern,
                            force_full=force_full,
                            default_meeting_type=default_meeting_type,
                        )
                        st.session_state.index_built = True
                        st.session_state.last_index_msg = msg
                        st.success(msg)
                    except Exception as e:
                        st.exception(e)

        if st.session_state.get("last_index_msg"):
            st.caption(st.session_state.last_index_msg)

        cpath = Path(chroma_dir)
        if cpath.is_dir() and any(cpath.iterdir()):
            st.caption("Vector index on disk (`index_manifest.json` tracks file hashes).")
        else:
            st.caption("No index yet — run **Sync transcripts** first.")

    st.title("Govind Agrawal · Anaxee")
    st.caption(
        "Strategic Q&A over your indexed discussions—speaks as CEO, not as an assistant product."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Discussion notes (reference)", expanded=False):
                    st.caption("Excerpts and file metadata used for this reply.")
                    st.text(msg["sources"])

    recent_filter = int(recent_days) if recent_days and int(recent_days) > 0 else None

    if prompt := st.chat_input(
        "Ask a question about your meetings…",
        disabled=not api_ok,
    ):
        chroma_path = Path(chroma_dir)
        if not chroma_path.is_dir() or not any(chroma_path.iterdir()):
            st.warning("Sync transcripts in the sidebar before asking questions.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.spinner("One moment."):
                try:
                    out = ask_ceo(
                        prompt,
                        chroma_path,
                        collection,
                        top_k,
                        filter_recent_days=recent_filter,
                    )
                    text = out.get("final_answer") or out.get("ceo_answer") or str(out)
                    meta = out.get("retrieved_metadata") or []
                    lines = [json.dumps(m, ensure_ascii=False) for m in meta]
                    block = out.get("retrieved_context", "") or ""
                    if lines:
                        sources = "METADATA:\n" + "\n".join(lines) + "\n\n---\n\n" + block
                    else:
                        sources = block
                except Exception as e:
                    text = f"**Error:** `{e}`"
                    sources = ""
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": text,
                    "sources": sources,
                }
            )
            st.rerun()


main()
