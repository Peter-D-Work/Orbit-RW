"""Checkpoint discovery: stable-write window, SHA-256, optional tensor finiteness."""

from __future__ import annotations

import hashlib
import json
import math
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VerifiedCheckpoint:
    path: Path
    sha256: str
    size_bytes: int
    verified_finite: bool
    finite_checked: bool


def wait_for_stable_file(
    path: Path,
    *,
    stable_window_s: float = 1.0,
    poll_s: float = 0.1,
    timeout_s: float = 30.0,
) -> bool:
    """Return True when ``path`` exists and size is unchanged for ``stable_window_s``."""
    deadline = time.monotonic() + timeout_s
    last_size: int | None = None
    stable_since: float | None = None
    while time.monotonic() < deadline:
        if not path.is_file():
            last_size = None
            stable_since = None
            time.sleep(poll_s)
            continue
        size = path.stat().st_size
        now = time.monotonic()
        if last_size == size:
            if stable_since is not None and (now - stable_since) >= stable_window_s:
                return True
            if stable_since is None:
                stable_since = now
        else:
            last_size = size
            stable_since = now
        time.sleep(poll_s)
    return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_tensors_finite(path: Path) -> tuple[bool, bool]:
    """Return ``(finite, checked)``. ``checked`` is False when torch is unavailable."""
    try:
        import torch
    except ImportError:
        return True, False

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    except Exception:
        return False, True

    stack: list[Any] = [payload]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif hasattr(item, "numel") and hasattr(item, "isfinite"):
            try:
                if item.numel() > 0 and not bool(item.isfinite().all().item()):
                    return False, True
            except Exception:
                return False, True
    return True, True


def published_checkpoint_ok(path: Path) -> bool:
    """True when ``path`` and its finite-check marker are a trustworthy published save.

    The engine writes the marker only after loading the checkpoint and checking
    every tensor. The backend environment usually has no torch, so here the marker
    must match the bytes and the file must be an intact torch zip archive; a full
    load also runs when torch is importable.
    """
    marker_path = path.with_suffix(".finite.json")
    if any(item.is_symlink() or not item.is_file() for item in (path, marker_path)):
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if not isinstance(marker, dict) or marker.get("sha256") != sha256_file(path):
            return False
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                return False
            if not any(name.endswith("/data.pkl") for name in archive.namelist()):
                return False
    except (OSError, ValueError, zipfile.BadZipFile):
        return False
    return checkpoint_tensors_finite(path)[0]


def metrics_row_finite(row: dict[str, Any]) -> bool:
    for key in ("reward", "episode_length", "fps"):
        if key not in row:
            continue
        value = row[key]
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            return False
    return True


def verify_checkpoint(
    path: Path,
    *,
    stable_window_s: float = 1.0,
) -> VerifiedCheckpoint | None:
    if not wait_for_stable_file(path, stable_window_s=stable_window_s):
        return None
    if not path.is_file():
        return None
    digest = sha256_file(path)
    finite, checked = checkpoint_tensors_finite(path)
    return VerifiedCheckpoint(
        path=path,
        sha256=digest,
        size_bytes=path.stat().st_size,
        verified_finite=finite if checked else False,
        finite_checked=checked,
    )
