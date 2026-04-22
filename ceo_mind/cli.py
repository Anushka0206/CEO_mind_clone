"""CLI: build transcript index and ask the CEO mind."""

from __future__ import annotations

import argparse
import os
import sys

from ceo_mind.graph import build_index_graph, build_qa_graph


def main() -> None:
    default_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(default_dir)

    p = argparse.ArgumentParser(description="CEO virtual mind (LangGraph + Chroma + OpenAI)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="Incremental index: embed new/changed transcripts into Chroma")
    pi.add_argument(
        "--dir",
        default=project_root,
        help="Directory containing transcript .txt files (default: project root)",
    )
    pi.add_argument("--glob", default="*.txt", help="Glob for transcript files")
    pi.add_argument(
        "--chroma",
        default=os.path.join(project_root, "chroma_db"),
        help="Chroma persist directory",
    )
    pi.add_argument("--collection", default="ceo_transcripts", help="Chroma collection name")
    pi.add_argument(
        "--full",
        action="store_true",
        help="Wipe the Chroma collection and re-embed all transcripts (still updates manifest)",
    )
    pi.add_argument(
        "--meeting-type",
        default="",
        help="Optional meeting_type metadata for all files in this run (e.g. sales, board)",
    )

    pq = sub.add_parser("ask", help="Retrieve context and answer as CEO persona")
    pq.add_argument("question", help="User question")
    pq.add_argument(
        "--chroma",
        default=os.path.join(project_root, "chroma_db"),
        help="Chroma persist directory",
    )
    pq.add_argument("--collection", default="ceo_transcripts", help="Chroma collection name")
    pq.add_argument("--top-k", type=int, default=6, help="Chunks to retrieve (clamped to 5–8)")
    pq.add_argument(
        "--recent-days",
        type=int,
        default=0,
        help="If >0, prefer chunks with metadata date within this many days (requires ISO dates in filenames)",
    )

    args = p.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY for embeddings and chat.", file=sys.stderr)
        sys.exit(1)

    if args.cmd == "index":
        graph = build_index_graph()
        out = graph.invoke(
            {
                "base_dir": args.dir,
                "transcript_glob": args.glob,
                "persist_directory": args.chroma,
                "collection_name": args.collection,
                "force_full_reindex": args.full,
                "default_meeting_type": args.meeting_type or "",
            }
        )
        print(out.get("index_message", out))
        return

    graph = build_qa_graph()
    recent = args.recent_days if args.recent_days and args.recent_days > 0 else None
    out = graph.invoke(
        {
            "user_question": args.question,
            "persist_directory": args.chroma,
            "collection_name": args.collection,
            "top_k": args.top_k,
            "filter_recent_days": recent,
        }
    )
    print(out.get("final_answer", out.get("ceo_answer", out)))


if __name__ == "__main__":
    main()
