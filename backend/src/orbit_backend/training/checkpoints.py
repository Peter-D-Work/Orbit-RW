"""Checkpoint discovery: stable-write window, SHA-256, optional tensor finiteness."""

from __future__ import annotations

import hashlib
import math
import time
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
