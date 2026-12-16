"""In-process publish/subscribe event bus for SSE and WebSocket state sync."""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import UTC, datetime
import threading
from typing import Any


class EventBus:
    """Thread-safe event bus bridging sync worker threads/routes with async streams."""

    def __init__(self, *, max_history: int = 200) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []

    def publish(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            event: dict[str, Any] = {
                "seq": self._seq,
                "type": event_type,
                "timestamp": datetime.now(UTC).isoformat(),
                "payload": payload,
            }
            self._history.append(event)
            subscribers = list(self._subscribers)

        for loop, queue in subscribers:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(_enqueue_drop_oldest, queue, event)
            except RuntimeError:
                # Loop closed between check and call.
                pass
        return event

    def recent(self, *, after_seq: int = 0, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = [item for item in self._history if item["seq"] > after_seq]
        if limit > 0:
            items = items[-limit:]
        return items

    def subscribe(
        self, *, after_seq: int | None = 0
    ) -> tuple[asyncio.Queue[dict[str, Any]], list[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            backlog = (
                []
                if after_seq is None
                else [item for item in self._history if item["seq"] > after_seq]
            )
            self._subscribers.append((loop, queue))
        return queue, backlog

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [
                entry for entry in self._subscribers if entry[1] is not queue
            ]


def _enqueue_drop_oldest(queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(event)
    except asyncio.QueueFull:
        pass
