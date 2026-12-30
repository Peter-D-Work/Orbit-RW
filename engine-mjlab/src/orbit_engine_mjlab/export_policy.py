"""Policy export entry: policy.onnx + policy.pt + manifest.json + PT/ONNX check.

``python -m orbit_engine_mjlab.export_policy --spec SPEC --output-dir OUT``

Manifest is built exclusively from the TaskRevision contract — no HD1910 /
balance_config branches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import stat
import sys
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from orbit_engine_mjlab.deployment_adapter import (
    DEPLOYMENT_EXTENSIONS_KEY,
    PROTECTED_EXPORT_FILES,
    DeploymentAdapterError,
    open_output_dir_guard,
    parse_deployment_adapter_spec,
    run_configured_deployment_adapter,
    verify_output_dir_guard,
)
from orbit_engine_mjlab.dr_params import nominal_evaluation_task
from orbit_engine_mjlab.observation_contracts import student_input_contract
from orbit_engine_mjlab.observation_params import PRIVILEGED_ROLES, export_contract, export_field
from orbit_engine_mjlab.ppo_config import strip_ppo_training_hyperparameters
from orbit_engine_mjlab.smoke_spec import SmokeSpec, SpecRejected, ensure_within_root, load_smoke_spec
from orbit_engine_mjlab.translate_checks import canonical_home_value

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_SPEC = 4
EXIT_CONSISTENCY = 5
EXIT_ADAPTER = 6

ONNX_MAX_ABS_ERROR_THRESHOLD = 1e-5
MANIFEST_SCHEMA_VERSION = 1


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
    *,
    dir_fd: int | None = None,
) -> None:
    data = (json.dumps(payload, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    tmp_name = f".{path.name}.{secrets.token_hex(8)}.tmp"
    own_dir_fd = False
    if dir_fd is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        dir_fd = os.open(
            path.parent,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        own_dir_fd = True
    try:
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o666,
            dir_fd=dir_fd,
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                fd = -1
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        try:
            os.replace(
                tmp_name,
                path.name,
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
        except BaseException:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
    finally:
        if own_dir_fd:
            os.close(dir_fd)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_entry(path: Path) -> dict[str, Any]:
    return {"sha256": _sha256_file(path), "size_bytes": path.stat().st_size, "name": path.name}


def _task_contract(task_revision: dict[str, Any]) -> dict[str, Any]:
    if "balance_config" in task_revision or "BALANCE_TASK_ID" in task_revision:
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            "HD1910 / balance_config fields are not allowed",
            "task_revision",
        )
    sections = (
        "commands",
        "observations",
        "actions",
        "rewards",
        "terminations",
        "events",
        "randomization",
        "curriculum",
    )
    contract: dict[str, Any] = {
        "id": task_revision.get("id"),
        "task_id": task_revision.get("task_id"),
        "revision_number": task_revision.get("revision_number"),
        "control_dt": task_revision.get("control_dt"),
        "decimation": task_revision.get("decimation"),
        "content_sha256": task_revision.get("content_sha256"),
        "scene": task_revision.get("scene") or {},
        "role_binding": task_revision.get("role_binding") or {},
    }
    for section in sections:
        contract[section] = task_revision.get(section) or []
    # ORW-80: the exported contract carries no privileged (critic) inputs and no training-only
    # noise, delay or mounting-error params.
    contracts = task_revision.get("observation_contracts") or []
    privileged = {
        str(item.get("contract_id") or "")
        for item in contracts
        if isinstance(item, dict) and item.get("role") in PRIVILEGED_ROLES
    }
    student = student_input_contract(task_revision)
    student["fields"] = [export_field(item) for item in student.get("fields") or []]
    contract["observations"] = [export_field(item) for item in contract["observations"]]
    contract["observation_contracts"] = [
        {**item, "fields": [export_field(field) for field in item.get("fields") or []]}
        for item in contracts
        if isinstance(item, dict) and item.get("role") not in PRIVILEGED_ROLES
    ]
    contract["observation_mappings"] = [
        item
        for item in task_revision.get("observation_mappings") or []
        if not (
            isinstance(item, dict)
            and {item.get("source_contract_id"), item.get("target_contract_id")} & privileged
        )
    ]
    contract["action_contracts"] = task_revision.get("action_contracts") or []
    contract["observation_input"] = student
    contract["observations"] = list(student.get("fields") or contract["observations"])
    return contract


def _resolved_joint_pos_semantics(env: Any, contract: dict[str, Any]) -> dict[str, Any]:
    """Record the joint-position semantics and HOME vector actually used by ``env``.

    Raises ``SpecRejected`` if a relative term cannot be resolved from the live
    environment so an export can never fall back to parameter-order guesses.
    """
    result: dict[str, Any] = {}
    for field in contract.get("fields") or []:
        if not isinstance(field, dict) or str(field.get("component_type") or "") != "joint_pos":
            continue
        name = str(field.get("name") or "")
        if not name:
            continue
        if (field.get("params") or {}).get("relative_to") is None:
            result[name] = {"mode": "absolute"}
            continue
        try:
            term = env.observation_manager.get_term_cfg("actor", name)
            asset_cfg = term.params["asset_cfg"]
            asset = env.scene[asset_cfg.name]
            all_names = list(asset.joint_names)
            ids = asset_cfg.joint_ids
            id_list = list(range(len(all_names)))[ids] if isinstance(ids, slice) else [int(i) for i in ids]
            joint_names = [all_names[item] for item in id_list]
            home = [
                canonical_home_value(value)
                for value in asset.data.default_joint_pos[0, id_list].detach().cpu().tolist()
            ]
        except (AttributeError, KeyError, TypeError, IndexError) as exc:
            raise SpecRejected(
                "BINDING_INCOMPLETE",
                f"cannot resolve relative joint_pos field {name!r} in the built environment: {exc}",
                f"observations.{name}",
            ) from exc
        result[name] = {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": joint_names,
            "home": home,
        }
    return result


def _export_manifest(
    env: Any,
    *,
    task_revision: dict[str, Any],
    raw: dict[str, Any],
    checkpoint_sha256: str,
    observation_dim: int,
    action_dim: int,
    action_clip: dict[str, Any],
    files: dict[str, Any],
    consistency: dict[str, Any],
    action_runtime_scale_range: dict[str, list[float]] | None = None,
    action_target_limits: dict[str, dict[str, list[float]]] | None = None,
) -> dict[str, Any]:
    """Assemble ``manifest.json``; ``env`` is only read for relative joint_pos terms."""
    observation_contract = export_contract(student_input_contract(task_revision))
    task_contract = _task_contract(task_revision)
    semantics = None
    if "joint_pos_semantics" in observation_contract:
        semantics = _resolved_joint_pos_semantics(env, observation_contract)
        observation_contract["joint_pos_semantics"] = semantics
        task_contract["observation_input"]["joint_pos_semantics"] = semantics
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "export_id": raw.get("export_id"),
        "checkpoint_id": raw.get("checkpoint_id"),
        "checkpoint_sha256": checkpoint_sha256,
        "model_revision_id": raw.get("model_revision_id"),
        "task_revision_id": task_revision.get("id"),
        "task_revision": task_contract,
        "observation_dim": observation_dim,
        "observation_contract": observation_contract,
        "action_dim": action_dim,
        "action_clip": action_clip,
        "files": files,
        "consistency": consistency,
    }
    if action_runtime_scale_range:
        manifest["action_runtime_scale_range"] = action_runtime_scale_range
    if action_target_limits:
        manifest["action_target_limits"] = action_target_limits
    if semantics is not None:
        manifest["joint_pos_semantics"] = dict(semantics)
    return manifest


def _action_transform_manifest(
    action_manager: Any,
    *,
    runtime_scale_actions: set[str] | None = None,
) -> tuple[dict[str, list[float]], dict[str, dict[str, list[float]]]]:
    """Effective runtime action scale range and hardware target limits actually built.

    Evaluation/export builds the env from the nominal task, so
    ``action_runtime_scale_range`` records the pinned multiplier (``[1.0, 1.0]``) while
    ``action_target_limits`` records the per-joint absolute clamps that stay active. Only
    actions the task declared a ``runtime_scale_range`` for are reported in the scale map.
    """
    runtime_scale_range: dict[str, list[float]] = {}
    target_limits: dict[str, dict[str, list[float]]] = {}
    for term_name in action_manager.active_terms:
        term = action_manager.get_term(term_name)
        cfg = getattr(term, "cfg", None)
        declared_range = getattr(cfg, "runtime_scale_range", None)
        if declared_range is not None and (
            runtime_scale_actions is None or str(term_name) in runtime_scale_actions
        ):
            runtime_scale_range[str(term_name)] = [float(declared_range[0]), float(declared_range[1])]
        low = getattr(term, "_target_limit_low", None)
        high = getattr(term, "_target_limit_high", None)
        if low is None or high is None:
            continue
        lows = low[0].detach().cpu().tolist()
        highs = high[0].detach().cpu().tolist()
        per_joint = {
            str(joint): [float(lo), float(hi)]
            for joint, lo, hi in zip(term.target_names, lows, highs)
            if math.isfinite(lo) and math.isfinite(hi)
        }
        if per_joint:
            target_limits[str(term_name)] = per_joint
    return runtime_scale_range, target_limits


def _action_clip_manifest(action_manager: Any) -> dict[str, dict[str, list[float]]]:
    """Per action term, the resolved per-joint ``[low, high]`` clip actually applied by mjlab."""
    result: dict[str, dict[str, list[float]]] = {}
    for term_name in action_manager.active_terms:
        term = action_manager.get_term(term_name)
        if getattr(term.cfg, "clip", None) is None:
            continue
        bounds = term._clip[0].detach().cpu().tolist()
        per_joint = {
            str(joint): [float(lo), float(hi)]
            for joint, (lo, hi) in zip(term.target_names, bounds)
            if math.isfinite(lo) or math.isfinite(hi)
        }
        if per_joint:
            result[str(term_name)] = per_joint
    return result


def _load_export_as_smoke(spec_path: Path) -> tuple[SmokeSpec, dict[str, Any]]:
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SpecRejected("PATH_ESCAPE", "spec root must be a JSON object", "spec")
    adapted = dict(raw)
    raw_algorithm = raw.get("algorithm")
    if isinstance(raw_algorithm, dict):
        from orbit_engine_mjlab.distillation_config import inference_algorithm_profile

        adapted["algorithm"] = inference_algorithm_profile(raw_algorithm)
    adapted["num_envs"] = 1
    adapted.setdefault("max_iterations", 1)
    adapted.setdefault("seed", 0)
    tmp = spec_path.with_name("._export_as_smoke.json")
    tmp.write_text(json.dumps(adapted, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    try:
        smoke = load_smoke_spec(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    return smoke, raw


def _extract_obs_tensor(obs: Any) -> Any:
    """Return the actor observation tensor from a TensorDict, Mapping, dict, or raw tensor."""
    if isinstance(obs, Mapping) or (hasattr(obs, "keys") and hasattr(obs, "__getitem__")):
        keys = list(obs.keys())
        if "actor" in keys:
            return _extract_obs_tensor(obs["actor"])
        for key in keys:
            resolved = _extract_obs_tensor(obs[key])
            if resolved is not None and hasattr(resolved, "shape"):
                return resolved
        return None
    return obs


def _extract_onnx_input_dim(onnx_input_shape: Sequence[Any]) -> int:
    shape = list(onnx_input_shape)
    if not shape:
        raise RuntimeError("ONNX input shape is empty")
    if len(shape) > 1 and all(isinstance(dim, int) and not isinstance(dim, bool) for dim in shape[1:]):
        dim = int(np.prod(shape[1:]))
    elif isinstance(shape[-1], int) and not isinstance(shape[-1], bool):
        dim = int(shape[-1])
    else:
        raise RuntimeError(f"cannot determine static ONNX input dimension from shape {shape!r}")
    if dim <= 0:
        raise RuntimeError(f"ONNX input dimension must be positive, got {dim} from shape {shape!r}")
    return dim


def _resolve_obs_dim(
    obs: Any,
    *,
    onnx_input_shape: Sequence[Any] | None = None,
) -> int:
    """Extract actor observation dimension and optionally verify against ONNX input shape."""
    sample = _extract_obs_tensor(obs)
    if sample is None or not hasattr(sample, "shape"):
        raise RuntimeError("unable to extract observation tensor from environment observations")
    shape = tuple(int(dim) for dim in sample.shape)
    if not shape:
        raise RuntimeError("observation tensor must be at least 1D")
    obs_dim = int(np.prod(shape[1:])) if len(shape) > 1 else int(shape[0])
    if obs_dim <= 0:
        raise RuntimeError(f"resolved observation_dim must be positive, got {obs_dim}")
    if onnx_input_shape is not None:
        onnx_dim = _extract_onnx_input_dim(onnx_input_shape)
        if obs_dim != onnx_dim:
            raise RuntimeError(
                f"observation_dim mismatch: env observation dim {obs_dim} != "
                f"ONNX input dim {onnx_dim} (onnx_input_shape={list(onnx_input_shape)!r})"
            )
    return obs_dim


def _compare_pt_onnx(
    *,
    runner: Any,
    onnx_path: Path,
    num_samples: int = 8,
    seed: int = 0,
) -> tuple[dict[str, Any], list[Any]]:
    """Compare the exported ONNX graph against the same ``as_onnx()`` PT module."""
    import onnxruntime as ort
    import torch

    onnx_model = runner.alg.get_policy().as_onnx(verbose=False)
    onnx_model.to("cpu")
    onnx_model.eval()
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    feed_name = input_meta.name
    onnx_input_shape = list(input_meta.shape)
    dummy = onnx_model.get_dummy_inputs()
    if isinstance(dummy, (tuple, list)):
        dummy = dummy[0]
    shape = tuple(int(x) for x in dummy.shape)
    rng = np.random.default_rng(seed)
    errors: list[float] = []
    with torch.inference_mode():
        for _ in range(num_samples):
            sample = rng.standard_normal(shape, dtype=np.float32)
            tensor = torch.from_numpy(sample)
            pt_out = onnx_model(tensor)
            if isinstance(pt_out, (tuple, list)):
                pt_out = pt_out[0]
            pt_np = pt_out.detach().cpu().numpy()
            onnx_out = session.run(None, {feed_name: sample})[0]
            errors.append(
                float(
                    np.max(
                        np.abs(
                            np.asarray(pt_np, dtype=np.float64)
                            - np.asarray(onnx_out, dtype=np.float64)
                        )
                    )
                )
            )
    peak = max(errors) if errors else float("inf")
    return (
        {
            "max_abs_error": float(peak),
            "threshold": ONNX_MAX_ABS_ERROR_THRESHOLD,
            "passed": peak < ONNX_MAX_ABS_ERROR_THRESHOLD,
            "num_samples": num_samples,
            "backend": "onnxruntime",
        },
        onnx_input_shape,
    )


def _list_tree_fd(
    root_fd: int,
) -> tuple[set[str], set[str], set[str]]:
    """Walk a directory fd without following symlinks; return files/dirs/symlinks."""
    files: set[str] = set()
    dirs: set[str] = set()
    symlinks: set[str] = set()

    def _walk(fd: int, prefix: str) -> None:
        try:
            names = os.listdir(fd)
        except OSError:
            return
        for name in names:
            try:
                info = os.lstat(name, dir_fd=fd)
            except OSError:
                continue
            rel = f"{prefix}/{name}" if prefix else name
            if stat.S_ISDIR(info.st_mode):
                dirs.add(rel)
                try:
                    sub_fd = os.open(
                        name,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=fd,
                    )
                except OSError:
                    continue
                try:
                    _walk(sub_fd, rel)
                finally:
                    os.close(sub_fd)
            else:
                files.add(rel)
                if stat.S_ISLNK(info.st_mode):
                    symlinks.add(rel)

    _walk(root_fd, "")
    return files, dirs, symlinks


def _snapshot_output_tree(
    output_dir: Path, *, dir_fd: int | None = None
) -> tuple[set[str], set[str]]:
    own_fd = False
    if dir_fd is None:
        try:
            dir_fd = os.open(
                output_dir,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            )
            own_fd = True
        except OSError:
            return set(), set()
    try:
        files, dirs, _symlinks = _list_tree_fd(dir_fd)
        return files, dirs
    finally:
        if own_fd:
            os.close(dir_fd)


def _cleanup_failed_deployment(
    output_dir: Path,
    manifest_path: Path,
    before_files: set[str],
    before_dirs: set[str],
    *,
    dir_fd: int | None = None,
) -> None:
    """Remove adapter-created files/dirs and invalidate the base manifest.

    Never follows a swapped ``output_dir`` symlink; works relative to a
    verified directory fd. Never removes pre-existing core artifacts
    (policy.onnx / policy.pt) or any file that existed before the adapter ran.
    """
    own_fd = False
    if dir_fd is None:
        try:
            dir_fd = os.open(
                output_dir,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            )
            own_fd = True
        except OSError:
            return
    try:
        current_files, current_dirs, symlinks = _list_tree_fd(dir_fd)
        for rel in sorted(current_files):
            if rel in before_files and not (
                rel in symlinks and rel in PROTECTED_EXPORT_FILES
            ):
                continue
            try:
                os.unlink(rel, dir_fd=dir_fd)
            except OSError:
                pass
        for rel in sorted(
            current_dirs, key=lambda item: len(item.split("/")), reverse=True
        ):
            if rel in before_dirs:
                continue
            try:
                os.rmdir(rel, dir_fd=dir_fd)
            except OSError:
                pass
        try:
            manifest_abs = Path(os.path.abspath(manifest_path))
            output_abs = Path(os.path.abspath(output_dir))
            if manifest_abs.parent == output_abs:
                try:
                    os.unlink(manifest_abs.name, dir_fd=dir_fd)
                except OSError:
                    pass
        except OSError:
            pass
    finally:
        if own_fd:
            os.close(dir_fd)


def _apply_deployment_adapter(
    *,
    raw: dict[str, Any],
    output_dir: Path,
    manifest: dict[str, Any],
    manifest_path: Path,
    onnx_path: Path,
    task_revision: dict[str, Any],
    workspace_root: Path,
) -> dict[str, Any] | None:
    """Run the configured deployment adapter and atomically extend manifest.json.

    Returns ``None`` (and leaves ``manifest.json`` byte-identical in shape) when no
    ``deployment_adapter`` is configured. On adapter failure, adapter-created
    files and the base ``manifest.json`` are removed so a partial export cannot
    be mistaken for a successful one (pre-existing policy.onnx / policy.pt are
    never touched).
    """
    verified_output, dir_fd, _identity = open_output_dir_guard(output_dir)
    try:
        before_files, before_dirs = _snapshot_output_tree(
            verified_output, dir_fd=dir_fd
        )
        try:
            extension = run_configured_deployment_adapter(
                spec_raw=raw.get("deployment_adapter"),
                workspace_root=workspace_root,
                output_dir=verified_output,
                manifest=manifest,
                onnx_path=onnx_path,
                task_revision=task_revision,
            )
        except DeploymentAdapterError:
            _cleanup_failed_deployment(
                verified_output,
                manifest_path,
                before_files,
                before_dirs,
                dir_fd=dir_fd,
            )
            raise
        if extension is None:
            return None
        verify_output_dir_guard(verified_output, dir_fd)
        extended = dict(manifest)
        extended[DEPLOYMENT_EXTENSIONS_KEY] = extension
        _atomic_write_json(manifest_path, extended, dir_fd=dir_fd)
        return extension
    finally:
        os.close(dir_fd)


def run_export(*, smoke: SmokeSpec, raw: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    os.environ.setdefault("MUJOCO_GL", "disabled")
    if raw.get("deployment_adapter") is not None:
        # Fail fast on invalid adapter config before touching the GPU stack.
        parse_deployment_adapter_spec(
            raw.get("deployment_adapter"),
            workspace_root=smoke.workspace_root,
        )
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends

    from orbit_engine_mjlab.ppo import build_ppo_runner_cfg, _agent_cfg_dict
    from orbit_engine_mjlab.translate import build_env_cfg

    configure_torch_backends()
    device = str(raw.get("device") or "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    checkpoint = Path(str(raw["checkpoint_path"])).resolve()
    checkpoint = ensure_within_root(checkpoint, smoke.output_dir, field_name="checkpoint_path")

    env_cfg = build_env_cfg(replace(smoke, task_revision=nominal_evaluation_task(smoke.task_revision)))
    env_cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    raw_env = env
    action_clip = _action_clip_manifest(env.action_manager)
    runtime_scale_actions = {
        str(item.get("name") or item.get("component_type"))
        for item in smoke.task_revision.get("actions") or []
        if isinstance(item, dict)
        and item.get("component_type") == "joint_position"
        and isinstance(item.get("params"), dict)
        and item["params"].get("runtime_scale_range") is not None
    }
    action_runtime_scale_range, action_target_limits = _action_transform_manifest(
        env.action_manager, runtime_scale_actions=runtime_scale_actions
    )
    try:
        agent_cfg = build_ppo_runner_cfg(
            max_iterations=1,
            algorithm=strip_ppo_training_hyperparameters(smoke.algorithm),
            seed=int(raw.get("seed") or 0),
        )
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = MjlabOnPolicyRunner(env, _agent_cfg_dict(agent_cfg), str(output_dir / "rsl_rl"), device)
        runner.load(str(checkpoint), map_location=device)

        onnx_path = output_dir / "policy.onnx"
        runner.export_policy_to_onnx(str(output_dir), "policy.onnx")
        if not onnx_path.is_file():
            raise RuntimeError("export_policy_to_onnx did not write policy.onnx")

        pt_path = output_dir / "policy.pt"
        shutil.copy2(checkpoint, pt_path)

        # Move actor to CPU for consistency check.
        consistency, onnx_input_shape = _compare_pt_onnx(
            runner=runner,
            onnx_path=onnx_path,
            seed=int(raw.get("seed") or 0),
        )
        if not consistency["passed"]:
            raise RuntimeError(
                f"PT/ONNX max_abs_error {consistency['max_abs_error']} >= {ONNX_MAX_ABS_ERROR_THRESHOLD}"
            )

        obs = env.get_observations()
        observation_dim = _resolve_obs_dim(obs, onnx_input_shape=onnx_input_shape)
        action_dim = int(env.num_actions) if hasattr(env, "num_actions") else 0

        manifest = _export_manifest(
            raw_env,
            task_revision=smoke.task_revision,
            raw=raw,
            checkpoint_sha256=raw.get("checkpoint_sha256") or _sha256_file(checkpoint),
            observation_dim=observation_dim,
            action_dim=action_dim,
            action_clip=action_clip,
            action_runtime_scale_range=action_runtime_scale_range,
            action_target_limits=action_target_limits,
            files={
                "policy.onnx": _file_entry(onnx_path),
                "policy.pt": _file_entry(pt_path),
            },
            consistency=consistency,
        )
        manifest_path = output_dir / "manifest.json"
        _atomic_write_json(manifest_path, manifest)
        deployment_extensions = _apply_deployment_adapter(
            raw=raw,
            output_dir=output_dir,
            manifest=manifest,
            manifest_path=manifest_path,
            onnx_path=onnx_path,
            task_revision=smoke.task_revision,
            workspace_root=smoke.workspace_root,
        )
        result = {
            "ok": True,
            "max_abs_error": consistency["max_abs_error"],
            "passed": True,
            "onnx_path": str(onnx_path),
            "pt_path": str(pt_path),
            "manifest_path": str(manifest_path),
        }
        if deployment_extensions is not None:
            result[DEPLOYMENT_EXTENSIONS_KEY] = deployment_extensions
        return result
    finally:
        env.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ORBIT policy ONNX/PT export")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir).expanduser().resolve()
    try:
        smoke, raw = _load_export_as_smoke(Path(args.spec))
        if output_dir != smoke.output_dir.resolve():
            raise SpecRejected("PATH_ESCAPE", "CLI --output-dir must equal spec.output_dir", str(output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        from orbit_engine_mjlab.algorithms.registry import get_adapter_for_payload

        adapter = get_adapter_for_payload(smoke.algorithm)
        result = adapter.export(smoke=smoke, raw=raw, output_dir=output_dir)
        _atomic_write_json(output_dir / "result.json", result)
        print(json.dumps(result, ensure_ascii=True), flush=True)
        return EXIT_OK
    except SpecRejected as exc:
        payload = {"ok": False, "error": exc.as_error()}
        _atomic_write_json(output_dir / "result.json", payload)
        print(json.dumps(payload, ensure_ascii=True), flush=True)
        return EXIT_SPEC
    except DeploymentAdapterError as exc:
        payload = {"ok": False, "error": exc.as_error()}
        try:
            _atomic_write_json(output_dir / "result.json", payload)
        except OSError:
            pass
        print(json.dumps(payload, ensure_ascii=True), flush=True)
        return EXIT_ADAPTER
    except RuntimeError as exc:
        payload = {"ok": False, "error": {"code": "ONNX_CONSISTENCY", "message": str(exc)}}
        try:
            _atomic_write_json(output_dir / "result.json", payload)
        except OSError:
            pass
        print(json.dumps(payload, ensure_ascii=True), flush=True)
        return EXIT_CONSISTENCY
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
