"""CPU contract tests: per-joint action clip resolution, scale randomization params, manifest helper."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import (
    parse_action_over_limit,
    parse_action_runtime_scale_range,
    parse_action_scale_randomize,
    resolve_action_clip,
)

JOINTS = ["fl_hip", "fl_knee", "fr_hip", "fr_knee"]


def test_clip_none_stays_none() -> None:
    assert resolve_action_clip(None, joint_names=JOINTS, field_name="clip") is None


def test_scalar_pair_and_mapping_forms_resolve_per_joint() -> None:
    assert resolve_action_clip(0.5, joint_names=JOINTS, field_name="clip") == {j: (-0.5, 0.5) for j in JOINTS}
    assert resolve_action_clip([-0.2, 0.4], joint_names=JOINTS, field_name="clip") == {
        j: (-0.2, 0.4) for j in JOINTS
    }
    resolved = resolve_action_clip(
        {".*_hip": [-0.5, 0.5], "fl_knee": [-1.2, 1.2], "fr_knee": [-1, 1]},
        joint_names=JOINTS,
        field_name="clip",
    )
    assert resolved == {
        "fl_hip": (-0.5, 0.5),
        "fr_hip": (-0.5, 0.5),
        "fl_knee": (-1.2, 1.2),
        "fr_knee": (-1.0, 1.0),
    }


@pytest.mark.parametrize(
    "clip",
    [
        float("nan"),
        float("inf"),
        0.0,
        -2.0,
        True,
        [0.3, 0.3],
        [0.5, -0.5],
        [float("nan"), 1.0],
        [1.0],
        {},
        {"fl_hip": [1.0, -1.0]},
        {"fl_hip": [float("inf"), 5.0]},
        {"missing_joint": [-1.0, 1.0]},
        {"fl_hip": [-1.0, 1.0], "fl_.*": [-0.5, 0.5]},
        {"([": [-1.0, 1.0]},
        "wide",
    ],
)
def test_invalid_clip_rejected_not_dropped(clip: object) -> None:
    with pytest.raises(SpecRejected):
        resolve_action_clip(clip, joint_names=JOINTS, field_name="actions.act.clip")


def test_action_scale_randomize_params() -> None:
    parsed = parse_action_scale_randomize({"scale_range": [0.88, 1.0]}, field_name="events.asr")
    assert parsed.scale_range == (0.88, 1.0)
    assert parsed.action_name is None and parsed.per_joint is False
    identity = parse_action_scale_randomize(
        {"scale_range": [1.0, 1.0], "per_joint": True, "action_name": "act"}, field_name="events.asr"
    )
    assert identity.scale_range == (1.0, 1.0) and identity.per_joint is True and identity.action_name == "act"


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"scale_range": [0.0, 1.0]},
        {"scale_range": [-0.5, 1.0]},
        {"scale_range": [1.0, 0.9]},
        {"scale_range": [math.nan, 1.0]},
        {"scale_range": [0.5, math.inf]},
        {"scale_range": [0.5]},
        {"scale_range": [0.9, 1.0], "per_joint": "yes"},
        {"scale_range": [0.9, 1.0], "action_name": ""},
    ],
)
def test_action_scale_randomize_invalid_params_rejected(params: dict) -> None:
    with pytest.raises(SpecRejected):
        parse_action_scale_randomize(params, field_name="events.asr")


def test_action_clip_manifest_reports_resolved_bounds() -> None:
    torch = pytest.importorskip("torch")
    from orbit_engine_mjlab.export_policy import _action_clip_manifest

    clipped = SimpleNamespace(
        cfg=SimpleNamespace(clip={"hip": (-0.5, 0.5)}),
        target_names=["hip", "knee"],
        _clip=torch.tensor([[[-0.5, 0.5], [-math.inf, math.inf]]]),
    )
    plain = SimpleNamespace(cfg=SimpleNamespace(clip=None), target_names=["x"], _clip=None)
    manager = SimpleNamespace(
        active_terms=["act", "other"],
        get_term=lambda name: {"act": clipped, "other": plain}[name],
    )
    assert _action_clip_manifest(manager) == {"act": {"hip": [-0.5, 0.5]}}


def test_action_runtime_scale_range_params() -> None:
    assert parse_action_runtime_scale_range(None, field_name="a.b") is None
    assert parse_action_runtime_scale_range([0.88, 1.02], field_name="a.b") == (0.88, 1.02)
    assert parse_action_runtime_scale_range([1.0, 1.0], field_name="a.b") == (1.0, 1.0)
    for bad in ([0.0, 1.0], [-0.1, 1.0], [1.1, 0.9], [0.5], [math.nan, 1.0], [0.5, math.inf], "wide", True):
        with pytest.raises(SpecRejected):
            parse_action_runtime_scale_range(bad, field_name="actions.act.runtime_scale_range")


def test_action_over_limit_params() -> None:
    parsed = parse_action_over_limit({}, field_name="rewards.over")
    assert parsed.action_name is None
    assert parsed.overshoot == pytest.approx(0.3)
    assert parsed.use_hardware_limits is False
    explicit = parse_action_over_limit(
        {"action_name": "act", "overshoot": 0.15, "use_hardware_limits": True}, field_name="rewards.over"
    )
    assert explicit.action_name == "act" and explicit.overshoot == pytest.approx(0.15) and explicit.use_hardware_limits
    for bad in (
        {"overshoot": -0.1},
        {"overshoot": math.nan},
        {"overshoot": math.inf},
        {"use_hardware_limits": "yes"},
        {"action_name": ""},
    ):
        with pytest.raises(SpecRejected):
            parse_action_over_limit(bad, field_name="rewards.over")


def test_joint_target_limits_resolve_per_joint() -> None:
    resolved = resolve_action_clip(
        {"fl_hip": [-0.5, 0.5], "fr_knee": [-1.2, 1.2]},
        joint_names=JOINTS,
        field_name="actions.act.joint_target_limits",
    )
    assert resolved == {"fl_hip": (-0.5, 0.5), "fr_knee": (-1.2, 1.2)}
    with pytest.raises(SpecRejected):
        resolve_action_clip({"missing": [-1.0, 1.0]}, joint_names=JOINTS, field_name="actions.act.joint_target_limits")
