"""Incremental transcript indexing: manifest + hash per file (relative path keys)."""

from __future__ import annotations

import glob
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


MANIFEST_FILENAME = "index_manifest.json"
MANIFEST_VERSION = 1


def manifest_path(persist_directory: str) -> Path:
    return Path(persist_directory) / MANIFEST_FILENAME


def load_manifest(persist_directory: str) -> dict[str, Any]:
    path = manifest_path(persist_directory)
    if not path.is_file():
        return {"version": MANIFEST_VERSION, "files": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data.get("files"), dict):
            data["files"] = {}
        data.setdefault("version", MANIFEST_VERSION)
        return data
    except (json.JSONDecodeError, OSError):
        return {"version": MANIFEST_VERSION, "files": {}}


def save_manifest(persist_directory: str, data: dict[str, Any]) -> None:
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    path = manifest_path(persist_directory)
    payload = {"version": MANIFEST_VERSION, "files": data.get("files", {})}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def list_transcript_paths(base_dir: str, glob_pattern: str) -> list[str]:
    pattern = os.path.join(base_dir, glob_pattern)
    recursive = "**" in glob_pattern
    paths = sorted(glob.glob(pattern, recursive=recursive))
    return [p for p in paths if os.path.isfile(p)]


def rel_key(base_dir: str, full_path: str) -> str:
    return os.path.relpath(full_path, base_dir).replace("\\", "/")


@dataclass
class IncrementalIndexPlan:
    """Work needed for one indexing run."""

    purge_sources: list[str] = field(default_factory=list)
    paths_to_chunk: list[str] = field(default_factory=list)
    new_manifest_files: dict[str, dict[str, str]] = field(default_factory=dict)
    skipped_count: int = 0


def build_incremental_plan(
    base_dir: str,
    glob_pattern: str,
    persist_directory: str,
    *,
    force_full: bool = False,
) -> IncrementalIndexPlan:
    base_dir = os.path.abspath(base_dir)
    paths = list_transcript_paths(base_dir, glob_pattern)
    if not paths:
        raise FileNotFoundError(f"No files matching {glob_pattern!r} under {base_dir!r}")

    manifest = load_manifest(persist_directory)
    old_files: dict[str, Any] = dict(manifest.get("files", {}))
    current_keys = {rel_key(base_dir, p) for p in paths}

    plan = IncrementalIndexPlan()
    new_map: dict[str, dict[str, str]] = {}

    if force_full:
        plan.purge_sources = list(old_files.keys()) if old_files else []
        plan.paths_to_chunk = list(paths)
        for p in paths:
            rk = rel_key(base_dir, p)
            new_map[rk] = {"sha256": file_sha256(p)}
        plan.new_manifest_files = new_map
        return plan

    # Removed transcripts → drop from index
    for key in old_files:
        if key not in current_keys:
            plan.purge_sources.append(key)

    for p in paths:
        rk = rel_key(base_dir, p)
        digest = file_sha256(p)
        prev = old_files.get(rk, {})
        prev_hash = prev.get("sha256") if isinstance(prev, dict) else None
        if prev_hash == digest:
            plan.skipped_count += 1
            new_map[rk] = {"sha256": digest}
        else:
            plan.paths_to_chunk.append(p)
            plan.purge_sources.append(rk)
            new_map[rk] = {"sha256": digest}

    plan.new_manifest_files = new_map
    return plan
