"""Minimal Teacher Import entry: freeze a checkpoint so Resume / Warm Start reject it.

Full teacher registry, observation contracts, and artifact versioning belong to a
later issue. This module only records a frozen marker.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from orbit_backend.ids import new_id


class TeacherStore:
    def __init__(self, workspace: Path) -> None:
        self._path = workspace / "teachers.json"

    def _read(self) -> list[dict[str, Any]]:
        if not self._path.is_file():
            return []
        payload = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            return []
        return [item for item in payload if isinstance(item, dict)]

    def _write(self, rows: list[dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        os.replace(tmp, self._path)

    def list_teachers(self) -> list[dict[str, Any]]:
        return self._read()

    def is_teacher(self, *, checkpoint_id: str | None = None, sha256: str | None = None) -> bool:
        for row in self._read():
            if checkpoint_id and row.get("checkpoint_id") == checkpoint_id:
                return True
            if sha256 and row.get("sha256") == sha256:
                return True
        return False

    def import_checkpoint(
        self,
        *,
        checkpoint_id: str,
        sha256: str,
        project_id: str,
    ) -> dict[str, Any]:
        rows = self._read()
        for row in rows:
            if row.get("checkpoint_id") == checkpoint_id:
                return row
        record = {
            "id": new_id("tch"),
            "checkpoint_id": checkpoint_id,
            "sha256": sha256,
            "project_id": project_id,
            "role": "teacher",
            "frozen": True,
        }
        rows.append(record)
        self._write(rows)
        return record
