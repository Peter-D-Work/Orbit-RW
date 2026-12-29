"""Single-env evaluation entry: trajectory.npz + optional rollout.mp4.

``python -m orbit_engine_mjlab.evaluate --spec SPEC --output-dir OUT``
"""

from __future__ import annotations

import argparse
import ctypes.util
import hashlib
import json
import math
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from orbit_engine_mjlab.observation_params import export_contract
from orbit_engine_mjlab.dr_params import nominal_evaluation_task
from orbit_engine_mjlab.eval_twist import (
    command_record_targets,
    pin_twist_command,
    validate_twist_override,
)
from orbit_engine_mjlab.eval_metrics import (
    aggregate_cells,
    compute_cell_metrics,
    evaluate_pass_criteria,
)
from orbit_engine_mjlab.observation_contracts import (
    observation_group_name,
    policy_input_contract,
)
from orbit_engine_mjlab.ppo_config import strip_ppo_training_hyperparameters
from orbit_engine_mjlab.smoke_spec import SmokeSpec, SpecRejected, ensure_within_root, load_smoke_spec
from orbit_engine_mjlab.translate_checks import joint_pos_semantics

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_SPEC = 4

_DISABLED_GL_VALUES = frozenset({"disable", "disabled", "off", "false", "0"})
OSMESA_VIDEO_SKIP_REASON = (
    "CPU fallback has no working renderer for video: OSMesa (libOSMesa) is not "
    "available on this host, so the evaluation ran without video"
)


def osmesa_available() -> bool:
    """Whether the OSMesa software OpenGL library can be loaded on this host."""
    try:
        return ctypes.util.find_library("OSMesa") is not None
    except OSError:
        return False


def resolve_render_environment(raw: dict[str, Any]) -> tuple[str, bool, str | None]:
    """Resolve MUJOCO_GL, effective record_video, and any no-video reason.

    Never requests OSMesa when it is unavailable (MuJoCo would fail to import),
    and drops video recording when rendering is disabled or impossible. The
    evaluation itself is expected to complete in all cases.
    """
    gl = str(raw.get("mujoco_gl") or os.environ.get("MUJOCO_GL") or "osmesa")
    gl = gl.strip().lower()
    record_video = bool(raw.get("record_video", True))
    raw_reason = raw.get("video_skipped_reason")
    skip_reason = (
        str(raw_reason).strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
    )
    if skip_reason:
        record_video = False
    if gl == "osmesa" and not osmesa_available():
        if record_video:
            skip_reason = OSMESA_VIDEO_SKIP_REASON
        record_video = False
        gl = "disabled"
    if record_video and gl in _DISABLED_GL_VALUES:
        skip_reason = f"MUJOCO_GL={gl} disables rendering; the evaluation ran without video"
        record_video = False
    return gl, record_video, skip_reason


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _scalar(value: Any, operation: str = "mean") -> float:
    if hasattr(value, operation):
        value = getattr(value, operation)()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _load_eval_as_smoke(spec_path: Path) -> tuple[SmokeSpec, dict[str, Any]]:
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SpecRejected("PATH_ESCAPE", "spec root must be a JSON object", "spec")
    # Reuse smoke loader by injecting required training fields.
    adapted = dict(raw)
    raw_algorithm = raw.get("algorithm")
    if isinstance(raw_algorithm, dict):
        from orbit_engine_mjlab.distillation_config import inference_algorithm_profile

        adapted["algorithm"] = inference_algorithm_profile(raw_algorithm)
    adapted.setdefault("num_envs", 1)
    adapted.setdefault("max_iterations", 1)
    adapted["num_envs"] = 1
    tmp = spec_path.with_name("._eval_as_smoke.json")
    tmp.write_text(json.dumps(adapted, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    try:
        smoke = load_smoke_spec(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    return smoke, raw


def _write_minimal_mp4(path: Path) -> None:
    """Write a tiny but recognizable MP4 when VideoRecorder is unavailable."""
    # Minimal ftyp+mdat placeholder recognized as video/mp4 by browsers loosely;
    # real evals prefer VideoRecorder output.
    path.write_bytes(
        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        b"\x00\x00\x00\x08free"
        b"\x00\x00\x00\x08mdat"
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _joint_pos_fields(task_revision: dict[str, Any]) -> list[dict[str, Any]]:
    fields = [item for item in (task_revision.get("observations") or []) if isinstance(item, dict)]
    for contract in task_revision.get("observation_contracts") or []:
        if isinstance(contract, dict):
            fields.extend(
                item for item in (contract.get("fields") or []) if isinstance(item, dict)
            )
    return fields


def _scene_home_positions(scene: Any) -> dict[str, Any]:
    if not isinstance(scene, dict):
        return {}
    robot_init = scene.get("robot_init") or {}
    if not isinstance(robot_init, dict):
        return {}
    positions = robot_init.get("joint_positions") or {}
    return positions if isinstance(positions, dict) else {}


def _overlay_scene(task_revision: dict[str, Any], scene: dict[str, Any]) -> dict[str, Any]:
    copied = json.loads(json.dumps(task_revision))
    base_home = _scene_home_positions(task_revision.get("scene"))
    # One field at a time: contracts may reuse a field name with other joints.
    changed = sorted(
        {
            str(field.get("name") or "joint_pos")
            for field in _joint_pos_fields(task_revision)
            if (field.get("params") or {}).get("relative_to") is not None
            and joint_pos_semantics([field], robot_init_joint_positions=_scene_home_positions(scene))
            != joint_pos_semantics([field], robot_init_joint_positions=base_home)
        }
    )
    if changed:
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            (
                "protocol scene changes the HOME pose used by relative joint_pos "
                f"observation field(s) {', '.join(changed)}"
            ),
            "scene.robot_init.joint_positions",
        )
    copied["scene"] = dict(scene)
    return copied


CELL_SCHEMA_VERSION = 2
"""Version of persisted cell semantics; older cells are recomputed."""

SUMMARY_META_KEYS = (
    "steps",
    "episodes",
    "mean_reward",
    "terminated_episodes",
    "device",
    "mujoco_gl",
    "policy_id",
    "observation_contract",
    "observation_dim",
    "observation_group",
)


def protocol_cell_key(seed: int, scene_id: str) -> str:
    digest = hashlib.sha1(scene_id.encode("utf-8")).hexdigest()[:12]
    return f"{seed}_{digest}"


def _load_completed_cell(
    cells_dir: Path,
    *,
    cell_key: str,
    seed: int,
    scene_id: str,
    metric_ids: list[str],
    protocol_content_sha256: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    path = cells_dir / f"{cell_key}.json"
    if not path.is_file():
        return None, {}
    # The JSON is the commit point, written after cells/<key>.npz: a cell without
    # its trajectory artifact is incomplete and must be recomputed.
    if not (cells_dir / f"{cell_key}.npz").is_file():
        return None, {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, {}
    if not isinstance(payload, dict) or payload.get("status") != "completed":
        return None, {}
    if payload.get("cell_schema_version") != CELL_SCHEMA_VERSION:
        return None, {}
    if payload.get("seed") != seed or payload.get("scene_id") != scene_id:
        return None, {}
    stored_hash = payload.get("protocol_content_sha256")
    if protocol_content_sha256 and stored_hash != protocol_content_sha256:
        return None, {}
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        return None, {}
    for metric_id in metric_ids:
        value = metrics.get(metric_id)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            return None, {}
    summary_meta = payload.get("summary_meta")
    meta = dict(summary_meta) if isinstance(summary_meta, dict) else {}
    return {"seed": seed, "scene_id": scene_id, "metrics": dict(metrics)}, meta


def _persist_completed_cell(
    cells_dir: Path,
    *,
    cell_key: str,
    cell: dict[str, Any],
    protocol_content_sha256: str,
    summary_meta: dict[str, Any],
) -> None:
    payload: dict[str, Any] = {
        "status": "completed",
        "cell_schema_version": CELL_SCHEMA_VERSION,
        "seed": cell["seed"],
        "scene_id": cell["scene_id"],
        "metrics": dict(cell["metrics"]),
    }
    if protocol_content_sha256:
        payload["protocol_content_sha256"] = protocol_content_sha256
    if summary_meta:
        payload["summary_meta"] = {
            key: value for key, value in summary_meta.items() if value is not None
        }
    _atomic_write_json(cells_dir / f"{cell_key}.json", payload)


def install_safe_video_recorder(recorder: Any) -> dict[str, str | None]:
    """Make a VideoRecorder tolerate frame-render and video-encode failures.

    Failures in ``_record_frame`` (render) or ``_finish_recording`` (encode on
    episode end / close) are recorded in the returned state instead of failing
    the evaluation; recording is disabled and partial state cleared.
    """
    state: dict[str, str | None] = {"error": None}
    original_record_frame = recorder._record_frame  # noqa: SLF001
    original_finish_recording = recorder._finish_recording  # noqa: SLF001

    def _reset_recording_state() -> None:
        recorder.is_recording = False
        recorder.current_video_frames = []
        recorder.current_video_path = None
        recorder.trigger_type = None

    def _safe_record_frame() -> None:
        if state["error"] is not None:
            return
        try:
            original_record_frame()
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
            _reset_recording_state()

    def _safe_finish_recording() -> None:
        if state["error"] is not None:
            _reset_recording_state()
            return
        try:
            original_finish_recording()
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
            _reset_recording_state()

    recorder._record_frame = _safe_record_frame  # type: ignore[method-assign]  # noqa: SLF001
    recorder._finish_recording = _safe_finish_recording  # type: ignore[method-assign]  # noqa: SLF001
    return state


def _resolve_eval_contract(smoke: SmokeSpec, raw: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    policy_id = str(raw.get("policy_id") or "student")
    raw_contract = raw.get("observation_contract")
    if isinstance(raw_contract, dict) and raw_contract:
        contract = dict(raw_contract)
    else:
        contract = policy_input_contract(smoke.task_revision, policy_id=policy_id)
    group_name = str(raw.get("observation_group") or observation_group_name(contract))
    # The contract is persisted with results: no training-only params.
    return policy_id, export_contract(contract), group_name


def _sample_observations(env: Any) -> Any:
    if hasattr(env, "get_observations"):
        return env.get_observations()
    manager = getattr(env, "observation_manager", None)
    if manager is not None and hasattr(manager, "compute"):
        try:
            return manager.compute(update_history=True)
        except TypeError:
            return manager.compute()
    unwrapped = getattr(env, "unwrapped", None)
    if unwrapped is not None and unwrapped is not env:
        return _sample_observations(unwrapped)
    raise RuntimeError("evaluation environment does not expose observations")


def _obs_keys(sample_obs: Any) -> list[str]:
    if isinstance(sample_obs, dict) or (hasattr(sample_obs, "keys") and hasattr(sample_obs, "__getitem__")):
        return [str(key) for key in sample_obs.keys()]
    return []


def _require_group(sample_obs: Any, *, group_name: str, policy_id: str) -> Any:
    keys = _obs_keys(sample_obs)
    if keys and group_name not in keys:
        raise RuntimeError(
            f"evaluation observation group {group_name!r} is missing for policy {policy_id!r}"
        )
    if keys:
        return sample_obs[group_name]
    return sample_obs


def _eval_obs_groups(group_name: str) -> dict[str, tuple[str, ...]]:
    """Bind the PPO actor input to this policy's observation group for evaluation only."""
    if group_name == "actor":
        return {"actor": ("actor",), "critic": ("critic",)}
    # Teacher checkpoints were trained with matching actor/critic widths.
    return {"actor": (group_name,), "critic": (group_name,)}


def _resolve_twist_override(raw: dict[str, Any], task_revision: dict[str, Any]) -> Any:
    try:
        return validate_twist_override(raw.get("twist_override"), task=task_revision)
    except ValueError as exc:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", str(exc), "twist_override") from exc


def _sample_commands(raw_env: Any, targets: dict[str, str]) -> dict[str, np.ndarray]:
    manager = getattr(raw_env, "command_manager", None)
    if manager is None or not targets:
        return {}
    sampled: dict[str, np.ndarray] = {}
    for key, command_name in targets.items():
        try:
            command = manager.get_command(command_name)
        except Exception:
            continue
        if command is None:
            continue
        if hasattr(command, "detach"):
            values = command[0].detach().cpu().numpy()
        else:
            values = np.asarray(command[0])
        sampled[key] = np.asarray(values, dtype=np.float32).reshape(-1)
    return sampled


def _is_policy_artifact_target(raw: dict[str, Any]) -> bool:
    target = raw.get("target")
    return isinstance(target, dict) and target.get("kind") == "policy_artifact"


def _policy_artifact_architecture(smoke: SmokeSpec, raw: dict[str, Any]) -> dict[str, Any]:
    raw_arch = raw.get("network_architecture")
    arch = dict(raw_arch) if isinstance(raw_arch, dict) else {}
    hparams = dict((smoke.algorithm or {}).get("hyperparameters") or {})
    if not arch.get("actor_hidden_dims") and hparams.get("actor_hidden_dims"):
        arch["actor_hidden_dims"] = list(hparams["actor_hidden_dims"])
    if not arch.get("activation") and hparams.get("activation"):
        arch["activation"] = str(hparams["activation"])
    return arch


def _policy_artifact_normalization(contract: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    raw_norm = raw.get("normalization")
    if isinstance(raw_norm, dict) and raw_norm:
        return dict(raw_norm)
    contract_norm = contract.get("normalization")
    if isinstance(contract_norm, dict) and contract_norm:
        return dict(contract_norm)
    return {"mode": "none", "mean": [], "std": [], "count": 0}


def _build_frozen_policy_artifact_policy(
    *,
    checkpoint: Path,
    obs_dim: int | None,
    action_dim: int,
    contract: dict[str, Any],
    smoke: SmokeSpec,
    raw: dict[str, Any],
    group_name: str,
    policy_id: str,
    device: str,
) -> Any:
    """Load only the frozen actor weights and apply artifact normalization."""
    from orbit_engine_mjlab.distillation import (
        _apply_teacher_normalization,
        _load_teacher_actor,
        _teacher_forward,
    )
    from orbit_engine_mjlab.distillation_config import resolve_teacher_normalization

    if obs_dim is None or int(obs_dim) < 1:
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            "evaluation observation group did not expose a positive dimension",
            "observation_contract",
        )
    declared = contract.get("declared_dimension")
    if declared is not None and int(declared) != int(obs_dim):
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            f"observation dimension {obs_dim} does not match declared_dimension {declared}",
            "observation_contract.declared_dimension",
        )
    if int(action_dim) < 1:
        raise SpecRejected(
            "ACTION_CONTRACT_MISMATCH",
            "environment did not expose a positive action dimension",
            "actions",
        )
    normalization = _policy_artifact_normalization(contract, raw)
    manual_stats = resolve_teacher_normalization(normalization)
    if manual_stats is not None and len(manual_stats.mean) != int(obs_dim):
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            "teacher normalization dimension does not match teacher observation",
            "normalization",
        )
    architecture = _policy_artifact_architecture(smoke, raw)
    teacher_model = _load_teacher_actor(
        checkpoint=checkpoint,
        obs_dim=int(obs_dim),
        action_dim=int(action_dim),
        architecture=architecture,
        group_name=group_name,
        device=device,
        allow_internal_normalization=manual_stats is None,
    )

    def _policy(obs: Any) -> Any:
        obs_tensor = _require_group(obs, group_name=group_name, policy_id=policy_id)
        if hasattr(obs_tensor, "to"):
            obs_tensor = obs_tensor.to(device=device)
        normed = _apply_teacher_normalization(obs_tensor, manual_stats)
        mean, _std = _teacher_forward(teacher_model, normed, group_name)
        return mean

    return _policy


def _adapt_policy(policy: Any, group_name: str) -> Any:
    if group_name == "actor":
        return policy

    def _wrapped(obs: Any) -> Any:
        if isinstance(obs, dict) or (hasattr(obs, "keys") and hasattr(obs, "__getitem__")):
            if group_name not in list(obs.keys()):
                raise RuntimeError(f"evaluation observation group {group_name!r} is missing")
            adapted = dict(obs)
            adapted["actor"] = obs[group_name]
            return policy(adapted)
        return policy(obs)

    return _wrapped


def _group_for_field(task_revision: dict[str, Any], *, contract_id: str | None, field_name: str, fallback: str) -> str:
    from orbit_engine_mjlab.observation_contracts import resolve_observation_contracts

    contracts = resolve_observation_contracts(task_revision)
    if contract_id:
        for contract in contracts:
            if str(contract.get("contract_id") or "") == contract_id:
                return observation_group_name(contract)
        raise RuntimeError(f"observation contract {contract_id!r} is missing for field {field_name!r}")
    for contract in contracts:
        names = [str(item.get("name") or "") for item in (contract.get("fields") or []) if isinstance(item, dict)]
        if field_name in names:
            return observation_group_name(contract)
    return fallback


def _field_values_from_obs(raw_env: Any, *, group_name: str, field_name: str) -> float:
    manager = getattr(raw_env, "observation_manager", None)
    if manager is None:
        raise RuntimeError("evaluation environment does not expose an observation manager")
    active = getattr(manager, "active_terms", {}) or {}
    names = list(active.get(group_name) or [])
    if field_name not in names:
        raise RuntimeError(
            f"observation field {field_name!r} is missing from group {group_name!r}"
        )
    term_cfg = manager.get_term_cfg(group_name, field_name)
    obs = term_cfg.func(raw_env, **term_cfg.params)
    if hasattr(obs, "detach"):
        values = obs[0].detach().cpu().reshape(-1).tolist()
    else:
        values = list(obs[0])
    if not values:
        raise RuntimeError(f"observation field {field_name!r} produced no values")
    return float(sum(float(item) for item in values) / len(values))


def run_evaluation(*, smoke: SmokeSpec, raw: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    _resolve_twist_override(raw, smoke.task_revision)
    protocol = raw.get("protocol")
    if isinstance(protocol, dict) and protocol:
        return _run_protocol_evaluation(smoke=smoke, raw=raw, output_dir=output_dir)
    return _run_single_evaluation(smoke=smoke, raw=raw, output_dir=output_dir)


def _run_protocol_evaluation(*, smoke: SmokeSpec, raw: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    protocol = dict(raw["protocol"])
    seeds = [int(item) for item in protocol.get("seeds") or []]
    scenes = list(protocol.get("scenes") or [])
    metrics = list(protocol.get("metrics") or [])
    if not seeds or not scenes or not metrics:
        raise RuntimeError("protocol evaluation requires seeds, scenes and metrics")
    metric_ids = [str(item["metric_id"]) for item in metrics]
    protocol_content_sha256 = str(protocol.get("content_sha256") or "")
    cells_dir = output_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    root_traj = output_dir / "trajectory.npz"
    cells: list[dict[str, Any]] = []
    last_summary: dict[str, Any] = {}
    base_task = dict(smoke.task_revision)
    reused_cells = 0
    computed_cells = 0
    for seed in seeds:
        for scene_item in scenes:
            scene_id = str(scene_item.get("scene_id") or "")
            if "inherit_task_scene" in scene_item:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"protocol scene {scene_id!r} carries inherit_task_scene; "
                    "eval specs must contain scenes already resolved by the control plane",
                    "protocol.scenes.inherit_task_scene",
                )
            scene = dict(scene_item.get("scene") or {})
            cell_key = protocol_cell_key(seed, scene_id)
            completed, summary_meta = _load_completed_cell(
                cells_dir,
                cell_key=cell_key,
                seed=seed,
                scene_id=scene_id,
                metric_ids=metric_ids,
                protocol_content_sha256=protocol_content_sha256,
            )
            if completed is not None:
                if not last_summary and summary_meta:
                    last_summary = summary_meta
                cells.append(completed)
                reused_cells += 1
                continue
            cell_raw = dict(raw)
            cell_raw["seed"] = seed
            cell_raw["record_video"] = False
            cell_raw["task_revision"] = _overlay_scene(base_task, scene)
            cell_smoke = replace(smoke, task_revision=cell_raw["task_revision"], seed=seed)
            # Derive the work directory from the hashed cell key so an untrusted
            # scene_id can never escape output_dir.
            cell_dir = output_dir / f"cell_{cell_key}"
            cell_dir.mkdir(parents=True, exist_ok=True)
            last_summary = _run_single_evaluation(
                smoke=cell_smoke,
                raw=cell_raw,
                output_dir=cell_dir,
                collect_protocol=True,
                protocol_metrics=metrics,
            )
            cell = {
                "seed": seed,
                "scene_id": scene_id,
                "metrics": dict(last_summary.get("cell_metrics") or {}),
            }
            # Keep a trajectory at the evaluation root for artifact registration.
            traj_src = cell_dir / "trajectory.npz"
            if not traj_src.is_file():
                raise RuntimeError(
                    f"protocol cell seed={seed} scene={scene_id} did not produce trajectory.npz"
                )
            data = traj_src.read_bytes()
            _atomic_write_bytes(cells_dir / f"{cell_key}.npz", data)
            _atomic_write_bytes(root_traj, data)
            # Persist each finished (scene, seed) cell so a restart can resume.
            # The JSON is written last and is the cell's commit point.
            _persist_completed_cell(
                cells_dir,
                cell_key=cell_key,
                cell=cell,
                protocol_content_sha256=protocol_content_sha256,
                summary_meta={key: last_summary.get(key) for key in SUMMARY_META_KEYS},
            )
            cells.append(cell)
            computed_cells += 1

    if not root_traj.is_file():
        for seed in seeds:
            for scene_item in scenes:
                scene_id = str(scene_item.get("scene_id") or "")
                cell_traj = cells_dir / f"{protocol_cell_key(seed, scene_id)}.npz"
                if cell_traj.is_file():
                    _atomic_write_bytes(root_traj, cell_traj.read_bytes())
                    break
            if root_traj.is_file():
                break

    aggregates = aggregate_cells(cells, metric_ids)
    passed = evaluate_pass_criteria(aggregates, protocol.get("pass_criteria"))
    protocol_result: dict[str, Any] = {
        "protocol_id": protocol.get("id"),
        "target": raw.get("target"),
        "status": "completed",
        "cells": cells,
        "aggregates": aggregates,
        "pass": passed,
    }
    if reused_cells:
        protocol_result["resumed"] = {
            "reused_cells": reused_cells,
            "computed_cells": computed_cells,
        }
    summary: dict[str, Any] = {
        **{key: last_summary.get(key) for key in (
            "steps", "episodes", "mean_reward", "terminated_episodes", "device",
            "mujoco_gl", "policy_id", "observation_contract", "observation_dim",
            "observation_group",
        )},
        "cells": cells,
        "aggregates": aggregates,
        "pass": passed,
        "protocol_result": protocol_result,
        "seeds": seeds,
    }
    if isinstance(raw.get("twist_override"), dict):
        summary["twist_override"] = last_summary.get("twist_override", raw["twist_override"])
    if reused_cells:
        summary["resumed"] = {"reused_cells": reused_cells, "computed_cells": computed_cells}
    _atomic_write_json(output_dir / "summary.json", summary)
    return {"ok": True, **summary, "trajectory_path": str(root_traj), "video_path": None}


def _run_single_evaluation(
    *,
    smoke: SmokeSpec,
    raw: dict[str, Any],
    output_dir: Path,
    collect_protocol: bool = False,
    protocol_metrics: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    import torch

    gl, record_video, video_skipped_reason = resolve_render_environment(raw)
    # Select the backend before importing mjlab/mujoco, and never inherit a
    # PYOPENGL_PLATFORM that disagrees with MUJOCO_GL.
    os.environ["MUJOCO_GL"] = gl
    os.environ.pop("PYOPENGL_PLATFORM", None)

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from mjlab.utils.wrappers import VideoRecorder

    from orbit_engine_mjlab.ppo import build_ppo_runner_cfg, _agent_cfg_dict
    from orbit_engine_mjlab.translate import build_env_cfg

    configure_torch_backends()
    device = str(raw.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu"))

    max_steps = int(raw.get("max_steps") or 250)
    num_episodes = int(raw.get("num_episodes") or 1)
    seed = int(raw.get("seed") or smoke.seed)
    checkpoint = Path(str(raw["checkpoint_path"])).resolve()
    checkpoint = ensure_within_root(checkpoint, smoke.output_dir, field_name="checkpoint_path")
    policy_id, contract, group_name = _resolve_eval_contract(smoke, raw)

    nominal_task = nominal_evaluation_task(smoke.task_revision)
    twist_override = _resolve_twist_override(raw, smoke.task_revision)
    record_targets = command_record_targets(nominal_task)

    def _make_env(render_mode: str | None) -> Any:
        env_cfg = build_env_cfg(replace(smoke, task_revision=nominal_task))
        if twist_override is not None:
            try:
                pin_twist_command(env_cfg, nominal_task, twist_override)
            except ValueError as exc:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", str(exc), "twist_override") from exc
        env_cfg.seed = seed
        env_cfg.scene.num_envs = 1
        env_cfg.viewer.width = 640
        env_cfg.viewer.height = 360
        return ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

    def _observation_dim(env_obj: Any) -> int | None:
        sample_obs = _sample_observations(env_obj)
        group = _require_group(sample_obs, group_name=group_name, policy_id=policy_id)
        if hasattr(group, "shape"):
            shape = tuple(int(dim) for dim in group.shape)
            return int(shape[-1]) if shape else None
        return None

    env: Any = None
    video_recorder_state: dict[str, str | None] = {"error": None}
    try:
        if record_video:
            try:
                env = _make_env("rgb_array")
                env.reset(seed=seed)
                observation_dim = _observation_dim(env)
            except Exception as exc:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
                env = None
                video_skipped_reason = (
                    f"video renderer unavailable ({type(exc).__name__}: {exc}); "
                    "the evaluation ran without video"
                )
                record_video = False
        if env is None:
            env = _make_env(None)
            env.reset(seed=seed)
            observation_dim = _observation_dim(env)
        raw_env = env
        if record_video:
            video_folder = output_dir / "videos"
            video_folder.mkdir(parents=True, exist_ok=True)
            env = VideoRecorder(
                env,
                video_folder=video_folder,
                step_trigger=lambda step: step == 0,
                video_length=max_steps * num_episodes,
                disable_logger=True,
            )
            video_recorder_state = install_safe_video_recorder(env)
        agent_cfg = build_ppo_runner_cfg(
            max_iterations=1,
            algorithm=strip_ppo_training_hyperparameters(smoke.algorithm),
            seed=seed,
        )
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        if _is_policy_artifact_target(raw):
            action_dim = int(getattr(env, "num_actions", 0) or 0)
            policy = _build_frozen_policy_artifact_policy(
                checkpoint=checkpoint,
                obs_dim=observation_dim,
                action_dim=action_dim,
                contract=contract,
                smoke=smoke,
                raw=raw,
                group_name=group_name,
                policy_id=policy_id,
                device=device,
            )
        else:
            runner_cfg = _agent_cfg_dict(agent_cfg)
            runner_cfg["obs_groups"] = _eval_obs_groups(group_name)
            runner = MjlabOnPolicyRunner(env, runner_cfg, str(output_dir / "rsl_rl"), device)
            runner.load(str(checkpoint), map_location=device)
            policy = _adapt_policy(runner.get_inference_policy(device=device), group_name)

        joint_pos_rows: list[np.ndarray] = []
        joint_vel_rows: list[np.ndarray] = []
        imu_rows: list[np.ndarray] = []
        contact_rows: list[np.ndarray] = []
        reward_rows: list[np.ndarray] = []
        body_pos_rows: list[np.ndarray] = []
        body_quat_rows: list[np.ndarray] = []
        body_names: list[str] = []
        reward_total = 0.0
        terminated = 0
        steps = 0
        last_publish = 0.0
        dt = float(raw_env.step_dt)
        step_rewards: list[float] = []
        episode_returns: list[float] = []
        terminated_flags: list[bool] = []
        field_values: dict[str, list[float]] = {}
        reward_term_steps: dict[str, list[float]] = {}
        command_rows: dict[str, list[np.ndarray]] = {key: [] for key in record_targets}
        needed_fields = [
            item
            for item in (protocol_metrics or [])
            if item.get("kind") == "field_threshold_rate" and item.get("field_name")
        ]

        with torch.inference_mode():
            for episode in range(num_episodes):
                raw_env.reset(seed=(seed + episode) % 2147483648)
                obs = _sample_observations(env)
                _require_group(obs, group_name=group_name, policy_id=policy_id)
                episode_return = 0.0
                episode_terminated = False
                for _ in range(max_steps):
                    started = time.monotonic()
                    command_sample = _sample_commands(raw_env, record_targets)
                    actions = policy(obs)
                    obs, reward, dones, extras = env.step(actions)
                    for key in record_targets:
                        value = command_sample.get(key)
                        if value is not None:
                            command_rows[key].append(value)
                    measured = _scalar(reward)
                    reward_total += measured
                    episode_return += measured
                    step_rewards.append(measured)
                    steps += 1
                    done_flag = bool(_scalar(dones, "sum"))
                    terminated += int(done_flag)
                    if done_flag:
                        episode_terminated = True
                    for metric in needed_fields:
                        field_name = str(metric.get("field_name"))
                        group = _group_for_field(
                            smoke.task_revision,
                            contract_id=str(metric.get("observation_contract_id") or "") or None,
                            field_name=field_name,
                            fallback=group_name,
                        )
                        sampled = _field_values_from_obs(
                            raw_env, group_name=group, field_name=field_name
                        )
                        field_values.setdefault(field_name, []).append(float(sampled))

                    robot = raw_env.scene["robot"]
                    jp = robot.data.joint_pos[0].detach().cpu().numpy()
                    jv = robot.data.joint_vel[0].detach().cpu().numpy()
                    joint_pos_rows.append(jp.astype(np.float32))
                    joint_vel_rows.append(jv.astype(np.float32))

                    if hasattr(robot.data, "projected_gravity_b"):
                        imu = robot.data.projected_gravity_b[0].detach().cpu().numpy()
                    else:
                        imu = robot.data.root_link_quat_w[0].detach().cpu().numpy()
                    imu_rows.append(np.asarray(imu, dtype=np.float32))

                    if hasattr(robot.data, "body_link_pos_w"):
                        bpos = robot.data.body_link_pos_w[0].detach().cpu().numpy()
                        bquat = robot.data.body_link_quat_w[0].detach().cpu().numpy()
                        body_pos_rows.append(bpos.astype(np.float32))
                        body_quat_rows.append(bquat.astype(np.float32))
                        if not body_names and hasattr(robot, "body_names"):
                            body_names = [str(n) for n in robot.body_names]

                    # Contact: soft presence via net contact forces when available.
                    if hasattr(robot.data, "body_link_contact_forces_w"):
                        forces = robot.data.body_link_contact_forces_w[0].detach().cpu().numpy()
                        contact_rows.append((np.linalg.norm(forces, axis=-1) > 1e-3).astype(np.float32))
                    else:
                        contact_rows.append(np.zeros((jp.shape[0],), dtype=np.float32))

                    term_vec = np.asarray([measured], dtype=np.float32)
                    if isinstance(extras, dict):
                        log = extras.get("log") or extras.get("reward") or {}
                        if isinstance(log, dict) and log:
                            keys = sorted(log.keys())
                            term_vec = np.asarray(
                                [_scalar(log[k]) for k in keys],
                                dtype=np.float32,
                            )
                            for key in keys:
                                reward_term_steps.setdefault(str(key), []).append(_scalar(log[key]))
                    reward_rows.append(term_vec)

                    done = bool(_scalar(dones, "sum"))
                    now = time.monotonic()
                    if body_names and (now - last_publish >= 1 / 30 or done or steps == max_steps * num_episodes):
                        # Overwrite a single snapshot; slow viewers never stall the rollout.
                        _atomic_write_json(output_dir / "live.json", {
                            "step": steps, "episode": episode + 1, "dt": dt,
                            "reward": measured, "terminations": terminated,
                            "body_names": body_names, "body_pos": body_pos_rows[-1].tolist(),
                            "body_quat": body_quat_rows[-1].tolist(), "joint_pos": jp.tolist(),
                        })
                        last_publish = now
                    if raw.get("realtime"):
                        time.sleep(max(0.0, dt - (time.monotonic() - started)))
                    if done:
                        break
                episode_returns.append(episode_return)
                terminated_flags.append(episode_terminated)
    finally:
        if env is not None:
            env.close()

    video_runtime_error = video_recorder_state.get("error")
    if video_runtime_error is not None:
        record_video = False
        video_skipped_reason = (
            f"video recording failed during rollout ({video_runtime_error}); "
            "the evaluation ran without video"
        )
    traj_path = output_dir / "trajectory.npz"
    trajectory_arrays: dict[str, Any] = {
        "joint_pos": np.stack(joint_pos_rows) if joint_pos_rows else np.zeros((0, 0), np.float32),
        "joint_vel": np.stack(joint_vel_rows) if joint_vel_rows else np.zeros((0, 0), np.float32),
        "imu": np.stack(imu_rows) if imu_rows else np.zeros((0, 0), np.float32),
        "contact": np.stack(contact_rows) if contact_rows else np.zeros((0, 0), np.float32),
        "reward_terms": np.stack(reward_rows) if reward_rows else np.zeros((0, 0), np.float32),
        "body_pos": np.stack(body_pos_rows) if body_pos_rows else np.zeros((0, 0, 3), np.float32),
        "body_quat": np.stack(body_quat_rows) if body_quat_rows else np.zeros((0, 0, 4), np.float32),
        "body_names": np.asarray(body_names),
        "dt": np.asarray([float(getattr(raw_env, "step_dt", 0.02))], dtype=np.float32),
    }
    for key, rows in command_rows.items():
        if rows:
            trajectory_arrays[key] = np.stack(rows)
    np.savez_compressed(traj_path, **trajectory_arrays)

    videos = sorted((output_dir / "videos").rglob("*.mp4")) if (output_dir / "videos").is_dir() else []
    video_out = output_dir / "rollout.mp4"
    if not record_video:
        video_out = None
    elif videos:
        video_out.write_bytes(videos[0].read_bytes())
    elif os.environ.get("ORBIT_EVAL_ALLOW_PLACEHOLDER_MP4") == "1":
        _write_minimal_mp4(video_out)
    else:
        raise RuntimeError(
            "evaluation did not produce an MP4 via VideoRecorder; "
            "set ORBIT_EVAL_ALLOW_PLACEHOLDER_MP4=1 only for non-AC local stubs"
        )

    summary = {
        "steps": steps,
        "episodes": num_episodes,
        "mean_reward": reward_total / max(steps, 1),
        "terminated_episodes": terminated if not collect_protocol else sum(1 for flag in terminated_flags if flag),
        "seed": seed,
        "device": device,
        "mujoco_gl": gl,
        "policy_id": policy_id,
        "observation_contract": contract,
        "observation_dim": observation_dim,
        "observation_group": group_name,
    }
    if video_skipped_reason:
        summary["video_skipped_reason"] = video_skipped_reason
    if twist_override is not None:
        summary["twist_override"] = twist_override
    if collect_protocol:
        summary["cell_metrics"] = compute_cell_metrics(
            protocol_metrics or [],
            step_rewards=step_rewards,
            episode_returns=episode_returns,
            terminated_flags=terminated_flags,
            field_values=field_values,
            reward_term_steps=reward_term_steps,
        )
    _atomic_write_json(output_dir / "summary.json", summary)
    return {"ok": True, **summary, "trajectory_path": str(traj_path), "video_path": str(video_out) if video_out else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ORBIT single-env evaluation")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir).expanduser().resolve()
    try:
        smoke, raw = _load_eval_as_smoke(Path(args.spec))
        if output_dir != smoke.output_dir.resolve():
            raise SpecRejected("PATH_ESCAPE", "CLI --output-dir must equal spec.output_dir", str(output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        gl, record_video, video_skipped_reason = resolve_render_environment(raw)
        os.environ["MUJOCO_GL"] = gl
        os.environ.pop("PYOPENGL_PLATFORM", None)
        raw = {**raw, "mujoco_gl": gl, "record_video": record_video}
        if video_skipped_reason:
            raw["video_skipped_reason"] = video_skipped_reason
        from orbit_engine_mjlab.algorithms.registry import get_adapter_for_payload

        adapter = get_adapter_for_payload(smoke.algorithm)
        result = adapter.evaluate(smoke=smoke, raw=raw, output_dir=output_dir)
        _atomic_write_json(output_dir / "result.json", result)
        print(json.dumps(result, ensure_ascii=True), flush=True)
        return EXIT_OK
    except SpecRejected as exc:
        payload = {"ok": False, "error": exc.as_error()}
        _atomic_write_json(output_dir / "result.json", payload)
        print(json.dumps(payload, ensure_ascii=True), flush=True)
        return EXIT_SPEC
    except Exception as exc:
        payload = {
            "ok": False,
            "error": {"code": "INTERNAL", "message": f"{type(exc).__name__}: {exc}"},
            "traceback": traceback.format_exc(),
        }
        try:
            _atomic_write_json(output_dir / "result.json", payload)
        except OSError:
            pass
        print(json.dumps(payload, ensure_ascii=True), flush=True)
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
