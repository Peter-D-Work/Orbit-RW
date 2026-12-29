"""CPU-only tests for evaluation renderer selection (PET-199)."""

from __future__ import annotations

import pytest

from orbit_engine_mjlab import evaluate
from orbit_engine_mjlab.evaluate import (
    OSMESA_VIDEO_SKIP_REASON,
    resolve_render_environment,
)


def test_resolve_render_environment_keeps_egl_video(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate, "osmesa_available", lambda: False)
    gl, record, reason = resolve_render_environment(
        {"mujoco_gl": "egl", "record_video": True}
    )
    assert (gl, record, reason) == ("egl", True, None)


def test_resolve_render_environment_skips_osmesa_when_library_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluate, "osmesa_available", lambda: False)
    gl, record, reason = resolve_render_environment(
        {"mujoco_gl": "osmesa", "record_video": True}
    )
    assert gl == "disabled"
    assert record is False
    assert reason == OSMESA_VIDEO_SKIP_REASON


def test_resolve_render_environment_keeps_osmesa_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluate, "osmesa_available", lambda: True)
    gl, record, reason = resolve_render_environment(
        {"mujoco_gl": "osmesa", "record_video": True}
    )
    assert (gl, record, reason) == ("osmesa", True, None)


def test_resolve_render_environment_never_requests_osmesa_without_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluate, "osmesa_available", lambda: False)
    gl, record, reason = resolve_render_environment(
        {"mujoco_gl": "osmesa", "record_video": False}
    )
    assert gl == "disabled"
    assert record is False
    assert reason is None


def test_resolve_render_environment_honours_disabled_gl() -> None:
    gl, record, reason = resolve_render_environment(
        {"mujoco_gl": "disabled", "record_video": True}
    )
    assert gl == "disabled"
    assert record is False
    assert reason and "disables rendering" in reason


def test_resolve_render_environment_preserves_backend_skip_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluate, "osmesa_available", lambda: True)
    gl, record, reason = resolve_render_environment(
        {
            "mujoco_gl": "disabled",
            "record_video": False,
            "video_skipped_reason": "backend said no video",
        }
    )
    assert (gl, record, reason) == ("disabled", False, "backend said no video")
