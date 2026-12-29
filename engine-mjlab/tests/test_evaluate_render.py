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


class _DummyRecorder:
    def __init__(self, *, fail_frame: bool = False, fail_finish: bool = False) -> None:
        self.fail_frame = fail_frame
        self.fail_finish = fail_finish
        self.is_recording = True
        self.current_video_frames = [[1]]
        self.current_video_path = "x.mp4"
        self.trigger_type = "step"
        self.finished = False

    def _record_frame(self) -> None:
        if self.fail_frame:
            raise RuntimeError("render broke")

    def _finish_recording(self) -> None:
        if self.fail_finish:
            raise RuntimeError("encode broke")
        self.finished = True


def test_safe_video_recorder_catches_render_failure() -> None:
    recorder = _DummyRecorder(fail_frame=True)
    state = evaluate.install_safe_video_recorder(recorder)
    recorder._record_frame()  # type: ignore[attr-defined]
    assert state["error"] == "RuntimeError: render broke"
    assert recorder.is_recording is False
    assert recorder.current_video_frames == []
    recorder._record_frame()  # type: ignore[attr-defined]  # stays harmless
    assert state["error"] == "RuntimeError: render broke"


def test_safe_video_recorder_catches_encode_failures_in_step_and_close() -> None:
    recorder = _DummyRecorder(fail_finish=True)
    state = evaluate.install_safe_video_recorder(recorder)
    recorder._finish_recording()  # type: ignore[attr-defined]
    assert state["error"] == "RuntimeError: encode broke"
    assert recorder.is_recording is False
    assert recorder.current_video_frames == []
    assert recorder.current_video_path is None
    assert recorder.trigger_type is None
    recorder._finish_recording()  # type: ignore[attr-defined]  # close after failure
    assert state["error"] == "RuntimeError: encode broke"


def test_safe_video_recorder_keeps_success_path() -> None:
    recorder = _DummyRecorder()
    state = evaluate.install_safe_video_recorder(recorder)
    recorder._record_frame()  # type: ignore[attr-defined]
    recorder._finish_recording()  # type: ignore[attr-defined]
    assert state["error"] is None
    assert recorder.finished is True
