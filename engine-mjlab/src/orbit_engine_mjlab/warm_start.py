"""ORW-67: teacher-fold frozen-teacher warm start.

Initializes a student actor from a frozen teacher whose observation vector is
larger than the student's (for example a 61-D teacher with ``aux_cmd_a`` (4)
and ``aux_cmd_b`` (6) for a 51-D student).

Fold rule (exact when teacher-only inputs are constant zero and the student
contract has normalization mode ``none``)::

    teacher pre-activation: h = W @ ((x_t - mean) / d) + b
    d = std + eps          # teacher normalization mode "independent"
    d = 1, mean = 0        # teacher normalization mode "none"

    W'[:, j] = W[:, src[j]] / d[src[j]]
    b' = b - sum_src W[:, c] * mean[c] / d[c]
           + sum_dropped W[:, c] * (0 - mean[c]) / d[c]

``src`` maps each student observation column to its teacher column using the
ObservationMapping field alignment and each side's field layout. Mapped field
pairs must share component_type, canonicalized params and joint_pos semantics.
Teacher-only columns are folded into the bias at the constant zero value of
their ``uniform_vector`` command and dropped. Every later layer, bias and the
distribution parameters are copied directly when architectures match.

Caveat: the folded student reproduces only the warm-start teacher's raw
forward function, so it is exact only for states routed to that teacher expert;
other experts' targets are not represented by the initialization. Transforms
under ``teacher_input_transforms`` that target the warm-start expert are
rejected unless they are a provably exact ``pre_norm`` ``zero`` on dropped
constant-zero aux fields (already zero, so zeroing changes nothing).

Structured rejection codes (no silent fallback):

* ``WARM_START_TEACHER_INCOMPATIBLE`` - missing or incomplete mapping, field
  semantics/params mismatch, missing or disagreeing layouts/dimensions,
  incompatible architecture, non-finite folded weights, or state dict mismatch.
* ``WARM_START_AUX_NOT_CONSTANT`` - a teacher-only field is not a constant-zero
  ``uniform_vector`` command, so its contribution cannot be folded.
* ``WARM_START_NORMALIZATION_UNSUPPORTED`` - student normalization is active,
  the teacher checkpoint carries an embedded ``obs_normalizer`` while the
  artifact normalization mode is ``none``, normalization ``eps`` is invalid or
  not honored by the current teacher loader, or stats dimensions disagree.
* ``WARM_START_TRANSFORMS_UNSUPPORTED`` - a teacher_input_transform targets the
  warm-start expert and is not an exact no-op on dropped aux fields.

Module import never touches torch, mjlab, warp, or rsl_rl.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from orbit_engine_mjlab.observation_contracts import observation_group_name
from orbit_engine_mjlab.smoke_spec import SpecRejected, ensure_within_root
from orbit_engine_mjlab.translate_checks import parse_uniform_vector_params

WARM_START_FOLD_MODE = "teacher_fold"
# ORW-71 hook: on this base the teacher loader applies (x - mean) / std and
# ignores ``normalization.eps``. Flip to True and delegate to the shared
# ``resolve_teacher_normalization`` when ORW-71's std+eps loader is merged.
TEACHER_LOADER_HONORS_EPS = False


def _field_names(contract: dict[str, Any]) -> list[str]:
    return [
        str(field.get("name") or "")
        for field in (contract.get("fields") or [])
        if isinstance(field, dict)
    ]


def _canonical_params(value: Any) -> Any:
    """Canonical form for field params comparison (drop None, unify numeric types)."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key in sorted(value, key=str):
            item = value[key]
            if item is None:
                continue
            result[str(key)] = _canonical_params(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_canonical_params(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        try:
            numeric = float(value)
        except OverflowError:
            return value
        if math.isfinite(numeric) and numeric.is_integer():
            return int(numeric)
        return value
    return value


def _field_declarations(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(field.get("name") or ""): field
        for field in (contract.get("fields") or [])
        if isinstance(field, dict)
    }


def _joint_pos_semantics_for(contract: dict[str, Any], field_name: str) -> Any:
    field = _field_declarations(contract).get(field_name)
    if field is None or str(field.get("component_type") or "") != "joint_pos":
        return None
    stored = contract.get("joint_pos_semantics")
    if isinstance(stored, dict) and field_name in stored:
        return _canonical_params(stored[field_name])
    params = field.get("params") or {}
    raw_relative = params.get("relative_to") if isinstance(params, dict) else None
    if raw_relative is None:
        return {"mode": "absolute"}
    return {"mode": "relative", "relative_to": str(raw_relative)}


def _check_mapped_field_semantics(
    *,
    student_contract: dict[str, Any],
    teacher_contract: dict[str, Any],
    student_field: str,
    teacher_field: str,
    target: str,
) -> None:
    student_decl = _field_declarations(student_contract).get(student_field)
    teacher_decl = _field_declarations(teacher_contract).get(teacher_field)
    if student_decl is None or teacher_decl is None:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"field declaration missing for mapped pair teacher {teacher_field!r} -> student {student_field!r}",
            target,
        )
    student_type = str(student_decl.get("component_type") or "")
    teacher_type = str(teacher_decl.get("component_type") or "")
    if student_type != teacher_type:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"mapped fields have different component_type: teacher {teacher_field!r} is "
                f"{teacher_type!r} vs student {student_field!r} is {student_type!r}"
            ),
            target,
        )
    student_params = _canonical_params(student_decl.get("params") or {})
    teacher_params = _canonical_params(teacher_decl.get("params") or {})
    if student_params != teacher_params:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"mapped fields have incompatible params: teacher {teacher_field!r} "
                f"{teacher_params!r} vs student {student_field!r} {student_params!r}"
            ),
            target,
        )
    if student_type == "joint_pos":
        student_semantics = _joint_pos_semantics_for(student_contract, student_field)
        teacher_semantics = _joint_pos_semantics_for(teacher_contract, teacher_field)
        if student_semantics != teacher_semantics:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    f"mapped joint_pos fields have incompatible semantics: teacher {teacher_field!r} "
                    f"{teacher_semantics!r} vs student {student_field!r} {student_semantics!r}"
                ),
                target,
            )


def check_teacher_input_transforms(
    expert_rule_config: dict[str, Any] | None,
    *,
    expert_ids: set[str],
    dropped_field_names: set[str],
) -> tuple[list[dict[str, Any]], str]:
    """Reject transforms on the warm-start expert unless they are an exact no-op.

    A ``pre_norm`` ``zero`` on dropped constant-zero aux fields is exact: those
    raw inputs are already zero, so zeroing them changes nothing regardless of
    any ``when`` condition. Returns (active_transforms, status).
    """
    if not isinstance(expert_rule_config, dict):
        return [], "none"
    transforms = expert_rule_config.get("teacher_input_transforms") or []
    if not isinstance(transforms, list):
        return [], "none"
    active: list[dict[str, Any]] = []
    for index, entry in enumerate(transforms):
        if not isinstance(entry, dict):
            continue
        if str(entry.get("expert_id") or "") not in expert_ids:
            continue
        active.append(dict(entry))
        fields = entry.get("fields") or []
        if (
            str(entry.get("op") or "") == "zero"
            and str(entry.get("stage") or "") == "pre_norm"
            and isinstance(fields, list)
            and bool(fields)
            and all(isinstance(name, str) and name in dropped_field_names for name in fields)
        ):
            continue
        raise SpecRejected(
            "WARM_START_TRANSFORMS_UNSUPPORTED",
            (
                f"teacher_input_transforms[{index}] targets warm-start expert "
                f"{entry.get('expert_id')!r} and cannot be folded into warm start weights; "
                "only a pre_norm zero on dropped constant-zero aux fields is exact"
            ),
            f"expert_rule_config.teacher_input_transforms[{index}]",
        )
    if not active:
        return [], "none"
    return active, "equivalent_noop_pre_norm_zero_on_dropped_aux"


def warm_start_normalization_eps(normalization: dict[str, Any] | None) -> float:
    """Teacher normalization eps hook (ORW-71).

    ORW-71 adds an optional ``normalization.eps``. When the field is absent the
    legacy rule ``(x - mean) / std`` applies, i.e. ``eps = 0``. When present it
    must be a finite non-negative real and the denominator becomes ``std + eps``.
    """
    if not isinstance(normalization, dict) or "eps" not in normalization:
        return 0.0
    raw = normalization["eps"]
    if raw is None:
        # Optional field serialized as null means legacy /std (ORW-71).
        return 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise SpecRejected(
            "WARM_START_NORMALIZATION_UNSUPPORTED",
            "teacher normalization eps must be a finite non-negative number",
            "warm_start_teacher.normalization.eps",
        )
    try:
        value = float(raw)
    except OverflowError as exc:
        raise SpecRejected(
            "WARM_START_NORMALIZATION_UNSUPPORTED",
            "teacher normalization eps must be a finite non-negative number",
            "warm_start_teacher.normalization.eps",
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise SpecRejected(
            "WARM_START_NORMALIZATION_UNSUPPORTED",
            "teacher normalization eps must be a finite non-negative number",
            "warm_start_teacher.normalization.eps",
        )
    return value


def _resolve_teacher_normalization_stats(
    normalization: dict[str, Any],
) -> tuple[list[float], list[float]] | None:
    """Parse artifact-owned teacher normalization stats without sharing ORW-71 internals."""
    mode = str(normalization.get("mode") or "none")
    if mode == "none":
        return None
    if mode != "independent":
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            f"unsupported teacher normalization mode {mode!r}",
            "warm_start_teacher.normalization.mode",
        )
    mean = normalization.get("mean")
    std = normalization.get("std")
    if not isinstance(mean, list) or not isinstance(std, list) or not mean or len(mean) != len(std):
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            "teacher normalization mean and std must be non-empty lists of equal length",
            "warm_start_teacher.normalization",
        )
    for label, values in (("mean", mean), ("std", std)):
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                valid = False
            else:
                try:
                    valid = math.isfinite(float(value))
                except OverflowError:
                    valid = False
            if not valid:
                raise SpecRejected(
                    "OBS_MAPPING_INCOMPATIBLE",
                    f"teacher normalization {label} contains an invalid value",
                    f"warm_start_teacher.normalization.{label}[{index}]",
                )
            if label == "std" and float(value) <= 0.0:
                raise SpecRejected(
                    "OBS_MAPPING_INCOMPATIBLE",
                    "teacher normalization std must be positive",
                    f"warm_start_teacher.normalization.std[{index}]",
                )
    return ([float(value) for value in mean], [float(value) for value in std])


def _layout_offsets(layout: list[tuple[str, int]], *, label: str) -> tuple[dict[str, tuple[int, int]], int]:
    offsets: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, width in layout:
        if not isinstance(name, str) or not name:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"{label} observation field names must be non-empty",
                "warm_start_teacher",
            )
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"{label} observation field {name!r} has an invalid width {width!r}",
                "warm_start_teacher",
            )
        if name in offsets:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"{label} observation field {name!r} is duplicated in the layout",
                "warm_start_teacher",
            )
        offsets[name] = (offset, width)
        offset += width
    return offsets, offset


def _check_aux_constant_zero(
    *,
    teacher_contract: dict[str, Any],
    field_name: str,
    width: int,
    task_revision: dict[str, Any],
) -> None:
    target = f"warm_start_teacher.observation_contract.fields.{field_name}"
    fields = {
        str(field.get("name") or ""): field
        for field in (teacher_contract.get("fields") or [])
        if isinstance(field, dict)
    }
    field = fields.get(field_name)
    if field is None or str(field.get("component_type") or "") != "vector_commands":
        raise SpecRejected(
            "WARM_START_AUX_NOT_CONSTANT",
            (
                f"teacher-only field {field_name!r} is not a vector_commands field; "
                "only constant-zero uniform_vector commands can be folded"
            ),
            target,
        )
    params = field.get("params") or {}
    if not isinstance(params, dict):
        params = {}
    command_name = str(params.get("command_name") or "")
    commands = {
        str(cmd.get("name") or cmd.get("component_type") or ""): cmd
        for cmd in (task_revision.get("commands") or [])
        if isinstance(cmd, dict)
    }
    command = commands.get(command_name)
    if not command_name or command is None or str(command.get("component_type") or "") != "uniform_vector":
        raise SpecRejected(
            "WARM_START_AUX_NOT_CONSTANT",
            (
                f"teacher-only field {field_name!r} references command {command_name!r}, "
                "which is not a declared uniform_vector command"
            ),
            target,
        )
    try:
        parsed = parse_uniform_vector_params(
            command.get("params") or {},
            field_prefix=f"commands.{command_name}",
        )
    except SpecRejected as exc:
        raise SpecRejected(
            "WARM_START_AUX_NOT_CONSTANT",
            f"teacher-only field {field_name!r} command {command_name!r} is invalid: {exc.message}",
            target,
        ) from exc
    if parsed.dimension != width:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"teacher-only field {field_name!r} has width {width}, but command "
                f"{command_name!r} declares dimension {parsed.dimension}"
            ),
            target,
        )
    if any(value != 0.0 for value in parsed.low) or any(value != 0.0 for value in parsed.high):
        raise SpecRejected(
            "WARM_START_AUX_NOT_CONSTANT",
            (
                f"teacher-only field {field_name!r} command {command_name!r} is not constant zero "
                f"(low={list(parsed.low)}, high={list(parsed.high)}); dropped columns cannot be folded"
            ),
            target,
        )


def plan_teacher_fold(
    *,
    student_contract: dict[str, Any],
    teacher_contract: dict[str, Any],
    student_layout: list[tuple[str, int]],
    teacher_layout: list[tuple[str, int]],
    observation_mapping: dict[str, Any] | None,
    task_revision: dict[str, Any],
    teacher_normalization: dict[str, Any] | None,
    has_internal_normalizer: bool = False,
    student_obs_normalization: bool = False,
) -> dict[str, Any]:
    """Validate and resolve the teacher -> student fold plan (pure Python)."""
    student_id = str(student_contract.get("contract_id") or "")
    teacher_id = str(teacher_contract.get("contract_id") or "")
    student_normalization = dict(student_contract.get("normalization") or {})
    student_mode = str(student_normalization.get("mode") or "none")
    if student_mode != "none":
        raise SpecRejected(
            "WARM_START_NORMALIZATION_UNSUPPORTED",
            (
                "teacher_fold warm start requires the student observation contract normalization "
                f"mode 'none' (got {student_mode!r}); folding into weights would apply normalization twice"
            ),
            f"observation_contracts.{student_id}.normalization.mode",
        )
    if student_obs_normalization:
        raise SpecRejected(
            "WARM_START_NORMALIZATION_UNSUPPORTED",
            (
                "teacher_fold warm start requires obs_normalization disabled; the student actor "
                "would apply its own normalizer after the folded first layer"
            ),
            "algorithm.hyperparameters.obs_normalization",
        )

    student_offsets, student_total = _layout_offsets(student_layout, label="student")
    teacher_offsets, teacher_total = _layout_offsets(teacher_layout, label="teacher")
    if student_total < 1:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "student observation layout is empty",
            "warm_start_teacher",
        )
    if teacher_total < student_total:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"teacher observation dimension {teacher_total} is smaller than student dimension {student_total}",
            "warm_start_teacher",
        )

    if not isinstance(observation_mapping, dict):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"observation mapping between teacher contract {teacher_id!r} and "
                f"student contract {student_id!r} is missing"
            ),
            "observation_mappings",
        )
    mapping_id = str(observation_mapping.get("mapping_id") or "")
    mapping_target = f"observation_mappings.{mapping_id}" if mapping_id else "observation_mappings"
    if str(observation_mapping.get("missing") or "reject") != "reject":
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "observation mapping must use missing='reject' for teacher_fold warm start",
            f"{mapping_target}.missing",
        )
    source_id = str(observation_mapping.get("source_contract_id") or "")
    target_id = str(observation_mapping.get("target_contract_id") or "")
    if {source_id, target_id} != {teacher_id, student_id}:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"observation mapping {mapping_id!r} links contracts {source_id!r} and {target_id!r}, "
                f"expected teacher {teacher_id!r} and student {student_id!r}"
            ),
            mapping_target,
        )
    invert = source_id == student_id and target_id == teacher_id

    field_map = observation_mapping.get("field_map") or []
    if not isinstance(field_map, list) or not field_map:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"observation mapping {mapping_id!r} has an empty field_map",
            f"{mapping_target}.field_map",
        )
    teacher_to_student: dict[str, str] = {}
    student_to_teacher: dict[str, str] = {}
    for index, item in enumerate(field_map):
        entry_target = f"{mapping_target}.field_map[{index}]"
        if not isinstance(item, dict):
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                "observation mapping field_map entry must be an object",
                entry_target,
            )
        source_field = str(item.get("source_field") or "")
        target_field = str(item.get("target_field") or "")
        teacher_field, student_field = (
            (target_field, source_field) if invert else (source_field, target_field)
        )
        if teacher_field not in teacher_offsets:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"observation mapping references unknown teacher field {teacher_field!r}",
                entry_target,
            )
        if student_field not in student_offsets:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"observation mapping references unknown student field {student_field!r}",
                entry_target,
            )
        if teacher_field in teacher_to_student:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"observation mapping maps teacher field {teacher_field!r} more than once",
                entry_target,
            )
        if student_field in student_to_teacher:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"observation mapping maps to student field {student_field!r} more than once",
                entry_target,
            )
        _, teacher_width = teacher_offsets[teacher_field]
        _, student_width = student_offsets[student_field]
        if teacher_width != student_width:
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    f"field width mismatch for teacher {teacher_field!r} ({teacher_width}) -> "
                    f"student {student_field!r} ({student_width})"
                ),
                entry_target,
            )
        _check_mapped_field_semantics(
            student_contract=student_contract,
            teacher_contract=teacher_contract,
            student_field=student_field,
            teacher_field=teacher_field,
            target=entry_target,
        )
        teacher_to_student[teacher_field] = student_field
        student_to_teacher[student_field] = teacher_field

    uncovered = [name for name, _ in student_layout if name not in student_to_teacher]
    if uncovered:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                "observation mapping is incomplete; student fields without a teacher source: "
                + ", ".join(repr(name) for name in uncovered)
            ),
            f"{mapping_target}.field_map",
        )

    copied_fields: list[dict[str, Any]] = []
    copied_teacher_columns: list[int] = []
    for student_field, student_width in student_layout:
        teacher_field = student_to_teacher[student_field]
        student_offset, _ = student_offsets[student_field]
        teacher_offset, _ = teacher_offsets[teacher_field]
        copied_fields.append(
            {
                "student_field": student_field,
                "teacher_field": teacher_field,
                "student_offset": student_offset,
                "teacher_offset": teacher_offset,
                "width": student_width,
            }
        )
        copied_teacher_columns.extend(range(teacher_offset, teacher_offset + student_width))
    copied_set = set(copied_teacher_columns)

    dropped_fields: list[dict[str, Any]] = []
    for teacher_field, teacher_width in teacher_layout:
        if teacher_field in teacher_to_student:
            continue
        teacher_offset, _ = teacher_offsets[teacher_field]
        _check_aux_constant_zero(
            teacher_contract=teacher_contract,
            field_name=teacher_field,
            width=teacher_width,
            task_revision=task_revision,
        )
        dropped_fields.append(
            {
                "field": teacher_field,
                "teacher_offset": teacher_offset,
                "width": teacher_width,
                "constant_value": 0.0,
            }
        )
    dropped_teacher_columns = [column for column in range(teacher_total) if column not in copied_set]

    eps = warm_start_normalization_eps(teacher_normalization)
    if not isinstance(teacher_normalization, dict):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "warm start teacher metadata is missing normalization",
            "warm_start_teacher.normalization",
        )
    if eps != 0.0 and not TEACHER_LOADER_HONORS_EPS:
        raise SpecRejected(
            "WARM_START_NORMALIZATION_UNSUPPORTED",
            (
                f"teacher normalization eps={eps} is not honored by the base teacher loader "
                "(legacy /std); warm start cannot fold it consistently"
            ),
            "warm_start_teacher.normalization.eps",
        )
    stats = _resolve_teacher_normalization_stats(teacher_normalization)
    if stats is None:
        if has_internal_normalizer:
            raise SpecRejected(
                "WARM_START_NORMALIZATION_UNSUPPORTED",
                (
                    "teacher checkpoint carries an internal obs_normalizer while artifact "
                    "normalization mode is 'none'; cannot fold an embedded normalizer"
                ),
                "warm_start_teacher.normalization",
            )
        normalization_mode = "none"
        mean = [0.0] * teacher_total
        denominator = [1.0] * teacher_total
    else:
        mean_values, std_values = stats
        if len(mean_values) != teacher_total or len(std_values) != teacher_total:
            raise SpecRejected(
                "WARM_START_NORMALIZATION_UNSUPPORTED",
                (
                    f"teacher normalization dimension ({len(mean_values)}/{len(std_values)}) does not "
                    f"match teacher observation dimension {teacher_total}"
                ),
                "warm_start_teacher.normalization",
            )
        normalization_mode = "independent"
        mean = [float(value) for value in mean_values]
        denominator = []
        for index, std_value in enumerate(std_values):
            value = float(std_value) + eps
            if not math.isfinite(value) or value <= 0.0:
                raise SpecRejected(
                    "WARM_START_NORMALIZATION_UNSUPPORTED",
                    f"teacher normalization denominator std+eps is not positive at dimension {index}",
                    f"warm_start_teacher.normalization.std[{index}]",
                )
            denominator.append(value)

    return {
        "mapping_id": mapping_id,
        "student_contract_id": student_id,
        "teacher_contract_id": teacher_id,
        "teacher_dim": teacher_total,
        "student_dim": student_total,
        "copied_fields": copied_fields,
        "copied_student_columns": list(range(student_total)),
        "copied_teacher_columns": copied_teacher_columns,
        "dropped_teacher_columns": dropped_teacher_columns,
        "dropped_fields": dropped_fields,
        "normalization_mode": normalization_mode,
        "eps": eps,
        "mean": mean,
        "denominator": denominator,
    }


def _normalize_teacher_state_keys(raw_actor: dict[str, Any]) -> dict[str, Any]:
    state = dict(raw_actor)
    if "std" in state and "distribution.std_param" not in state:
        state["distribution.std_param"] = state.pop("std")
    if "log_std" in state and "distribution.log_std_param" not in state:
        state["distribution.log_std_param"] = state.pop("log_std")
    return state


def _first_layer_keys(
    student_state: dict[str, Any],
    teacher_state: dict[str, Any],
    plan: dict[str, Any],
) -> tuple[str, str]:
    teacher_dim = int(plan["teacher_dim"])
    student_dim = int(plan["student_dim"])
    candidates: list[str] = []
    for key, student_tensor in student_state.items():
        teacher_tensor = teacher_state.get(key)
        if teacher_tensor is None:
            continue
        if getattr(student_tensor, "ndim", None) != 2 or getattr(teacher_tensor, "ndim", None) != 2:
            continue
        if tuple(teacher_tensor.shape) != (int(student_tensor.shape[0]), teacher_dim):
            continue
        if int(student_tensor.shape[1]) != student_dim:
            continue
        candidates.append(key)
    if len(candidates) > 1:
        preferred = [key for key in candidates if key.endswith(".0.weight") or key == "0.weight"]
        if len(preferred) == 1:
            candidates = preferred
    if len(candidates) != 1:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                "cannot identify the teacher/student first layer weight for folding "
                f"(teacher input {teacher_dim}, student input {student_dim}); candidates: {sorted(candidates)}"
            ),
            "warm_start_teacher",
        )
    weight_key = candidates[0]
    if not weight_key.endswith("weight"):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"cannot locate the first-layer bias for weight key {weight_key!r}",
            "warm_start_teacher",
        )
    bias_key = weight_key[: -len("weight")] + "bias"
    if bias_key not in student_state or bias_key not in teacher_state:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"first-layer bias key {bias_key!r} is missing from the teacher or student actor",
            "warm_start_teacher",
        )
    student_bias = student_state[bias_key]
    teacher_bias = teacher_state[bias_key]
    if tuple(student_bias.shape) != tuple(teacher_bias.shape) or int(student_bias.shape[0]) != int(
        student_state[weight_key].shape[0]
    ):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"first-layer bias shape mismatch at {bias_key}: teacher {tuple(teacher_bias.shape)} "
                f"vs student {tuple(student_bias.shape)}"
            ),
            "warm_start_teacher",
        )
    return weight_key, bias_key


def fold_actor_state(
    teacher_state: dict[str, Any],
    student_state: dict[str, Any],
    plan: dict[str, Any],
) -> tuple[dict[str, Any], str, str]:
    """Fold a teacher actor state dict into the student shape (torch lazily imported)."""
    import torch

    weight_key, bias_key = _first_layer_keys(student_state, teacher_state, plan)
    missing = sorted(set(student_state) - set(teacher_state))
    unexpected = sorted(set(teacher_state) - set(student_state))
    if missing or unexpected:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"teacher actor state keys do not match the student actor: missing {missing}, unexpected {unexpected}",
            "warm_start_teacher",
        )
    first_keys = {weight_key, bias_key}
    for key, student_tensor in student_state.items():
        if key in first_keys:
            continue
        teacher_tensor = teacher_state[key]
        if tuple(teacher_tensor.shape) != tuple(student_tensor.shape):
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    f"shape mismatch at {key}: teacher {tuple(teacher_tensor.shape)} "
                    f"vs student {tuple(student_tensor.shape)}"
                ),
                "warm_start_teacher",
            )

    teacher_weight = teacher_state[weight_key].detach().to("cpu", dtype=torch.float64)
    teacher_bias = teacher_state[bias_key].detach().to("cpu", dtype=torch.float64)
    mean = torch.tensor(plan["mean"], dtype=torch.float64)
    denominator = torch.tensor(plan["denominator"], dtype=torch.float64)
    source_index = torch.tensor(plan["copied_teacher_columns"], dtype=torch.long)
    aux_index = torch.tensor(plan["dropped_teacher_columns"], dtype=torch.long)
    if int(teacher_weight.shape[1]) != int(denominator.numel()) or int(source_index.numel()) != int(
        plan["student_dim"]
    ):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"teacher first layer has {int(teacher_weight.shape[1])} inputs, expected "
                f"{int(denominator.numel())} from the observation layout"
            ),
            "warm_start_teacher",
        )
    shared_weight = teacher_weight[:, source_index]
    shared_denominator = denominator[source_index]
    folded_weight = shared_weight / shared_denominator.unsqueeze(0)
    folded_bias = teacher_bias - (shared_weight * (mean[source_index] / shared_denominator).unsqueeze(0)).sum(dim=1)
    if int(aux_index.numel()) > 0:
        aux_weight = teacher_weight[:, aux_index]
        aux_denominator = denominator[aux_index]
        folded_bias = folded_bias + (
            aux_weight * ((0.0 - mean[aux_index]) / aux_denominator).unsqueeze(0)
        ).sum(dim=1)

    folded: dict[str, Any] = {}
    for key, student_tensor in student_state.items():
        if key == weight_key:
            value = folded_weight.to(dtype=student_tensor.dtype, device=student_tensor.device)
        elif key == bias_key:
            value = folded_bias.to(dtype=student_tensor.dtype, device=student_tensor.device)
        else:
            value = teacher_state[key].detach().to(dtype=student_tensor.dtype, device=student_tensor.device).clone()
        if value.is_floating_point() and not bool(torch.isfinite(value).all().item()):
            raise SpecRejected(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"folded teacher actor tensor {key!r} contains non-finite values",
                "warm_start_teacher",
            )
        folded[key] = value
    return folded, weight_key, bias_key


def _resolve_teacher_metadata(spec: dict[str, Any], teachers: list[Any]) -> dict[str, Any]:
    meta = dict(spec)
    needs_lookup = not (
        isinstance(meta.get("observation_contract"), dict) and isinstance(meta.get("normalization"), dict)
    )
    if not needs_lookup:
        return meta
    match: dict[str, Any] | None = None
    artifact_id = spec.get("policy_artifact_id")
    for item in teachers:
        if not isinstance(item, dict):
            continue
        if artifact_id and item.get("policy_artifact_id") == artifact_id:
            match = item
            break
        if not artifact_id and item.get("checkpoint_path") == spec.get("checkpoint_path"):
            match = item
            break
    if match is not None:
        for key in (
            "observation_contract",
            "normalization",
            "network_architecture",
            "policy_id",
            "expert_id",
            "observation_group",
        ):
            if key not in meta and key in match:
                meta[key] = match[key]
    return meta


def fold_teacher_warm_start(
    runner: Any,
    env: Any,
    spec: dict[str, Any],
    *,
    output_dir: Path,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fold a frozen teacher actor into the student actor (ORW-67)."""
    # Lazy imports keep this module importable without torch/mjlab.
    from orbit_engine_mjlab.distillation import _state_mismatch
    from orbit_engine_mjlab.ppo import (
        _load_checkpoint_payload,
        _reset_warm_start_progress,
        _sha256_file,
    )

    context = dict(context or {})
    path = ensure_within_root(
        Path(str(spec.get("checkpoint_path") or "")),
        output_dir,
        field_name="warm_start_teacher.checkpoint_path",
    )
    hash_before = _sha256_file(path)
    declared = spec.get("file_hash")
    if not declared:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "warm_start_teacher requires the frozen artifact file_hash",
            "warm_start_teacher.file_hash",
        )
    if str(declared) != hash_before:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "warm start teacher file hash does not match the frozen artifact",
            "warm_start_teacher.file_hash",
        )
    payload = _load_checkpoint_payload(path)
    raw_actor = payload.get("actor_state_dict")
    if not isinstance(raw_actor, dict) or not raw_actor:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "warm start teacher checkpoint has no actor_state_dict",
            "warm_start_teacher.checkpoint_path",
        )
    actor_state = _normalize_teacher_state_keys(raw_actor)

    meta = _resolve_teacher_metadata(spec, list(context.get("teachers") or []))
    artifact_contract = meta.get("observation_contract")
    if not isinstance(artifact_contract, dict):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "warm start teacher metadata is missing observation_contract",
            "warm_start_teacher.observation_contract",
        )
    if not isinstance(meta.get("normalization"), dict):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "warm start teacher metadata is missing normalization",
            "warm_start_teacher.normalization",
        )
    task_revision = dict(context.get("task_revision") or {})
    contracts = [dict(item) for item in (context.get("contracts") or []) if isinstance(item, dict)]
    if not contracts:
        raw_contracts = task_revision.get("observation_contracts") or []
        contracts = [dict(item) for item in raw_contracts if isinstance(item, dict)]

    teacher_contract: dict[str, Any] | None = None
    artifact_id = str(artifact_contract.get("contract_id") or "")
    if artifact_id:
        for contract in contracts:
            if (
                str(contract.get("role") or "") == "teacher"
                and str(contract.get("contract_id") or "") == artifact_id
            ):
                teacher_contract = contract
                break
    if teacher_contract is None:
        policy_id = str(artifact_contract.get("policy_id") or "")
        for contract in contracts:
            if str(contract.get("role") or "") == "teacher" and str(contract.get("policy_id") or "") == policy_id:
                teacher_contract = contract
                break
    if teacher_contract is None:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "task revision does not declare a teacher observation contract matching the warm start teacher",
            "warm_start_teacher.observation_contract",
        )
    if _field_names(teacher_contract) != _field_names(artifact_contract):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "warm start teacher observation contract fields do not match the task teacher contract",
            "warm_start_teacher.observation_contract.fields",
        )
    declared_teacher = teacher_contract.get("declared_dimension")
    declared_artifact = artifact_contract.get("declared_dimension")
    if (
        declared_teacher is not None
        and declared_artifact is not None
        and int(declared_teacher) != int(declared_artifact)
    ):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"warm start teacher declared dimension {declared_artifact} does not match "
                f"task teacher contract dimension {declared_teacher}"
            ),
            "warm_start_teacher.observation_contract.declared_dimension",
        )
    student_contract = next(
        (contract for contract in contracts if str(contract.get("role") or "") == "student"),
        None,
    )
    if student_contract is None:
        raise SpecRejected(
            "OBS_CONTRACT_MISSING_STUDENT",
            "student observation contract is required for teacher_fold warm start",
            "observation_contracts",
        )

    layouts = dict(context.get("field_layouts") or {})
    teacher_group = observation_group_name(teacher_contract)
    teacher_layout_raw = layouts.get(teacher_group)
    if teacher_layout_raw is None and meta.get("observation_group"):
        teacher_layout_raw = layouts.get(str(meta["observation_group"]))
    if teacher_layout_raw is None:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"teacher observation group {teacher_group!r} has no engine term layout",
            "warm_start_teacher.observation_contract",
        )
    student_group = observation_group_name(student_contract)
    student_layout_raw = layouts.get(student_group)
    if student_layout_raw is None:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"student observation group {student_group!r} has no engine term layout",
            "observation_contracts",
        )
    teacher_layout = [(str(name), int(width)) for name, width in teacher_layout_raw]
    student_layout = [(str(name), int(width)) for name, width in student_layout_raw]

    mappings = context.get("observation_mappings")
    if not mappings:
        mappings = task_revision.get("observation_mappings") or []
    wanted = {str(teacher_contract.get("contract_id") or ""), str(student_contract.get("contract_id") or "")}
    observation_mapping = None
    for mapping in mappings or []:
        if not isinstance(mapping, dict):
            continue
        if {
            str(mapping.get("source_contract_id") or ""),
            str(mapping.get("target_contract_id") or ""),
        } == wanted:
            observation_mapping = mapping
            break

    has_internal_normalizer = any(str(key).startswith("obs_normalizer.") for key in actor_state)
    resolved = dict(context.get("resolved") or {})
    student_obs_normalization = bool(
        dict(resolved.get("hyperparameters") or {}).get("obs_normalization", False)
    )
    plan = plan_teacher_fold(
        student_contract=student_contract,
        teacher_contract=teacher_contract,
        student_layout=student_layout,
        teacher_layout=teacher_layout,
        observation_mapping=observation_mapping,
        task_revision=task_revision,
        teacher_normalization=dict(meta["normalization"]),
        has_internal_normalizer=has_internal_normalizer,
        student_obs_normalization=student_obs_normalization,
    )

    selected_teachers = [
        dict(item) for item in (context.get("teachers") or []) if isinstance(item, dict)
    ]
    artifact_id = str(spec.get("policy_artifact_id") or "")
    warm_start_expert_id: str | None = None
    for item in selected_teachers:
        if artifact_id and str(item.get("policy_artifact_id") or "") == artifact_id:
            candidate_expert = str(item.get("expert_id") or "")
            if candidate_expert:
                warm_start_expert_id = candidate_expert
            break
    candidate_expert_ids = {
        value
        for value in (
            warm_start_expert_id,
            str(teacher_contract.get("policy_id") or ""),
            str(meta.get("expert_id") or ""),
        )
        if value
    }
    active_transforms, transform_status = check_teacher_input_transforms(
        context.get("expert_rule_config"),
        expert_ids=candidate_expert_ids,
        dropped_field_names={str(item["field"]) for item in plan["dropped_fields"]},
    )

    fold_state = {
        key: value
        for key, value in actor_state.items()
        if not str(key).startswith("obs_normalizer.")
    }
    folded, weight_key, bias_key = fold_actor_state(
        fold_state,
        runner.alg.actor.state_dict(),
        plan,
    )
    try:
        runner.alg.actor.load_state_dict(folded, strict=True)
    except RuntimeError as exc:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"folded teacher actor weights do not fit the student actor: {exc}",
            "warm_start_teacher",
        ) from exc

    critic_loaded = False
    critic_state = payload.get("critic_state_dict")
    if isinstance(critic_state, dict) and critic_state:
        if _state_mismatch(critic_state, runner.alg.critic.state_dict()) is None:
            runner.alg.critic.load_state_dict(critic_state, strict=True)
            critic_loaded = True
    _reset_warm_start_progress(runner, env)

    hash_after = _sha256_file(path)
    if hash_after != hash_before:
        raise RuntimeError("warm start teacher weights changed during teacher fold")

    warnings: list[str] = []
    if warm_start_expert_id is None:
        warnings.append(
            "warm start teacher artifact is not among the selected teachers; the fold is exact "
            "only for states routed to the warm-start teacher expert"
        )
    report: dict[str, Any] = {
        "mode": WARM_START_FOLD_MODE,
        "policy_artifact_id": spec.get("policy_artifact_id"),
        "version": spec.get("version"),
        "file_hash": declared,
        "checkpoint_path": str(path),
        "file_hash_before": hash_before,
        "actor_loaded": True,
        "critic_loaded": critic_loaded,
        "warm_start_teacher_selected": warm_start_expert_id is not None,
        "teacher_observation_contract_id": plan["teacher_contract_id"],
        "student_observation_contract_id": plan["student_contract_id"],
        "observation_mapping_id": plan["mapping_id"],
        "teacher_dimension": plan["teacher_dim"],
        "student_dimension": plan["student_dim"],
        "mapped_fields": plan["copied_fields"],
        "copied_student_columns": plan["copied_student_columns"],
        "copied_teacher_columns": plan["copied_teacher_columns"],
        "dropped_teacher_columns": plan["dropped_teacher_columns"],
        "dropped_fields": plan["dropped_fields"],
        "active_teacher_input_transforms": active_transforms,
        "warnings": warnings,
        "teacher_internal_normalizer_dropped": bool(
            has_internal_normalizer and plan["normalization_mode"] == "independent"
        ),
        "fold_rule": {
            "name": WARM_START_FOLD_MODE,
            "student_normalization": "none",
            "teacher_normalization": plan["normalization_mode"],
            "eps": plan["eps"],
            "denominator": "std+eps" if plan["normalization_mode"] == "independent" else "1",
            "first_layer_weight_key": weight_key,
            "first_layer_bias_key": bias_key,
            "first_layer_weight": "W[:, copied_teacher_columns] / denominator[copied_teacher_columns]",
            "first_layer_bias": (
                "b - sum(W[:, copied] * mean[copied] / denominator[copied]) "
                "+ sum(W[:, dropped] * (aux_value - mean[dropped]) / denominator[dropped])"
            ),
            "aux_constant_value": 0.0,
            "later_layers": "copied_directly",
            "teacher_input_transforms_status": transform_status,
            "active_teacher_input_transforms": active_transforms,
            "exactness_scope": (
                "exact for states routed to the warm-start teacher expert only; "
                "other experts' targets are not represented"
            ),
        },
    }
    if warm_start_expert_id is not None:
        report["warm_start_expert_id"] = warm_start_expert_id
    return report
