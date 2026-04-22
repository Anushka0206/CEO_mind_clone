from __future__ import annotations

import os
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


def _clean_line(line: str) -> str:
    line = line.strip()
    if not line:
        return ""
    line = re.sub(r"^(UNKNOWN|SPEAKER_\d+)\s*:\s*", "", line, flags=re.IGNORECASE)
    return line.strip()


def parse_meeting_date_from_path(relative_path: str) -> str:
    """Return ISO date YYYY-MM-DD if found in path/filename, else empty string."""
    s = relative_path.replace("\\", "/")
    m = re.search(r"(20\d{2})-(\d{2})-(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return ""


def infer_meeting_type(relative_path: str, default: str) -> str:
    if default and default.strip():
        return default.strip()
    base = os.path.basename(relative_path)
    m = re.match(
        r"^(internal|board|sales|partner|vendor|customer|ops|strategy)_",
        base,
        re.IGNORECASE,
    )
    return m.group(1).lower() if m else ""


def chunk_transcript_paths(
    paths: list[str],
    base_dir: str,
    *,
    default_meeting_type: str = "",
    chunk_size: int = 1800,
    chunk_overlap: int = 200,
) -> tuple[list[str], list[dict]]:
    """Chunk listed files; metadata includes source_file, date, meeting_type, chunk_index."""
    base_dir = os.path.abspath(base_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[str] = []
    metadatas: list[dict] = []

    for full in paths:
        rel = os.path.relpath(full, base_dir).replace("\\", "/")
        raw = Path(full).read_text(encoding="utf-8", errors="replace")
        lines = [_clean_line(l) for l in raw.splitlines()]
        text = "\n".join(l for l in lines if l)
        date_iso = parse_meeting_date_from_path(rel)
        mtype = infer_meeting_type(rel, default_meeting_type)

        for i, chunk in enumerate(splitter.split_text(text)):
            all_chunks.append(chunk)
            metadatas.append(
                {
                    "source_file": rel,
                    "date": date_iso or "",
                    "meeting_type": mtype or "",
                    "chunk_index": i,
                }
            )

    return all_chunks, metadatas


def load_and_chunk_transcripts(
    base_dir: str,
    glob_pattern: str = "*.txt",
    chunk_size: int = 1800,
    chunk_overlap: int = 200,
    default_meeting_type: str = "",
) -> tuple[list[str], list[dict]]:
    """Load all matching transcripts (full batch)."""
    from ceo_mind.incremental import list_transcript_paths

    paths = list_transcript_paths(base_dir, glob_pattern)
    if not paths:
        raise FileNotFoundError(f"No files matching {glob_pattern} under {base_dir}")
    return chunk_transcript_paths(
        paths,
        base_dir,
        default_meeting_type=default_meeting_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
