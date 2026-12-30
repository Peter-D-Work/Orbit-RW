"""Detect a missing or stale ``frontend/dist`` build before uploading it to an instance."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Files that affect the built frontend bundle. Directories are scanned recursively.
_SOURCE_FILES = (
    "index.html",
    "package.json",
    "package-lock.json",
    "vite.config.ts",
    "tsconfig.json",
    "tsconfig.app.json",
    "tsconfig.node.json",
)
_SOURCE_DIRS = ("src",)


def _iso(timestamp_ns: int) -> str:
    return datetime.fromtimestamp(timestamp_ns / 1_000_000_000, UTC).isoformat().replace("+00:00", "Z")


def _newest_source(frontend_dir: Path) -> tuple[str | None, int | None]:
    newest_rel: str | None = None
    newest_ns: int | None = None
    candidates: list[tuple[str, Path]] = []
    for rel in _SOURCE_FILES:
        path = frontend_dir / rel
        if path.is_file():
            candidates.append((rel, path))
    for dirname in _SOURCE_DIRS:
        root = frontend_dir / dirname
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in ("node_modules", "__pycache__"))
            for name in sorted(filenames):
                path = Path(dirpath) / name
                if path.is_symlink() or not path.is_file():
                    continue
                rel = path.relative_to(frontend_dir).as_posix()
                candidates.append((rel, path))
    for rel, path in candidates:
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            continue
        if newest_ns is None or mtime_ns > newest_ns:
            newest_ns = mtime_ns
            newest_rel = rel
    return newest_rel, newest_ns


def inspect_frontend_build(repo_root: Path) -> dict[str, Any]:
    """Return whether ``frontend/dist/index.html`` is present and not older than its sources.

    ``status`` is ``missing``, ``stale`` or ``ok``. Repositories without frontend
    sources (e.g. minimal test fixtures) report ``ok`` as long as ``dist/index.html`` exists.
    """
    repo_root = Path(repo_root)
    frontend_dir = repo_root / "frontend"
    dist_index = frontend_dir / "dist" / "index.html"
    if not dist_index.is_file():
        return {
            "status": "missing",
            "detail": "frontend/dist/index.html is missing; build it first with: cd frontend && npm run build",
            "built_at": None,
            "newest_source_at": None,
            "newest_source": None,
        }
    try:
        built_ns = dist_index.stat().st_mtime_ns
    except OSError:
        return {
            "status": "missing",
            "detail": "frontend/dist/index.html cannot be read; rebuild with: cd frontend && npm run build",
            "built_at": None,
            "newest_source_at": None,
            "newest_source": None,
        }
    newest_rel, newest_ns = _newest_source(frontend_dir)
    built_at = _iso(built_ns)
    if newest_ns is not None and newest_ns > built_ns:
        newest_at = _iso(newest_ns)
        return {
            "status": "stale",
            "detail": (
                f"frontend/dist/index.html ({built_at}) is older than frontend/{newest_rel} ({newest_at}); "
                "rebuild it first with: cd frontend && npm run build"
            ),
            "built_at": built_at,
            "newest_source_at": newest_at,
            "newest_source": f"frontend/{newest_rel}",
        }
    return {
        "status": "ok",
        "detail": f"frontend/dist/index.html is up to date ({built_at})",
        "built_at": built_at,
        "newest_source_at": _iso(newest_ns) if newest_ns is not None else None,
        "newest_source": f"frontend/{newest_rel}" if newest_rel is not None else None,
    }
