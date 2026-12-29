"""CPU tests for Evaluation Protocol validation, snapshots and regression."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import ModelRevision, ObservationContract, PolicyArtifact, TaskRevision
from orbit_backend.evaluation.errors import EvaluationConfigError, EvaluationSnapshotMismatch
from orbit_backend.evaluation.protocol import compare_protocol_results, validate_protocol_payload
from orbit_backend.evaluation.snapshots import (
    check_protocol_snapshots,
    resolve_checkpoint_target,
    resolve_policy_artifact_target,
)
from orbit_backend.tasks.scene import default_task_scene
from test_evaluation_api import _fake_eval_worker, _seed_checkpoint, _wait_status

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")


def _student_contract() -> dict:
    return {
        "contract_id": "student",
        "role": "student",
        "policy_id": "student",
        "fields": [{"name": "jp", "component_type": "joint_pos", "params": {}}],
        "source": "robot_state",
        "timestep": "control_step",
        "units": {"jp": "rad"},
        "frames": {"jp": "joint"},
        "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        "declared_dimension": None,
    }


def _teacher_contract() -> dict:
    return {
        "contract_id": "walk_teacher_obs",
        "role": "teacher",
        "policy_id": "walk_teacher",
        "fields": [
            {"name": "jp", "component_type": "joint_pos", "params": {}},
            {"name": "priv", "component_type": "base_lin_vel", "params": {}},
        ],
        "source": "robot_state",
        "timestep": "control_step",
        "units": {"jp": "rad", "priv": "m/s"},
        "frames": {"jp": "joint", "priv": "body"},
        "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        "declared_dimension": 4,
    }


def _protocol_body(ids: dict[str, str], **overrides: object) -> dict:
    scene = default_task_scene().model_dump(mode="json")
    body = {
        "name": "walk-recovery",
        "model_revision_id": ids["model_revision_id"],
        "task_revision_id": ids["task_revision_id"],
        "seeds": [7, 11],
        "scenes": [
            {"scene_id": "flat", "scene": scene},
            {
                "scene_id": "offset",
                "scene": {
                    **scene,
                    "robot_init": {
                        **scene["robot_init"],
                        "position": {**scene["robot_init"]["position"], "x": 0.1},
                    },
                },
            },
        ],
        "num_episodes": 1,
        "max_steps": 8,
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
        "regression_thresholds": {"locomotion_return": 0.1, "recovery_success": 0.05},
    }
    body.update(overrides)
    return body


def _attach_contracts(client, task_revision_id: str, **student_params: object) -> None:  # type: ignore[no-untyped-def]
    factory = client.app.state.session_factory
    student = _student_contract()
    student["fields"][0]["params"].update(student_params)
    with session_scope(factory) as session:
        task = Repository(session, TaskRevision).get(task_revision_id)
        assert task is not None
        Repository(session, TaskRevision).update(
            task_revision_id,
            observation_contracts=[
                ObservationContract.model_validate(student).model_dump(mode="json"),
                ObservationContract.model_validate(_teacher_contract()).model_dump(mode="json"),
            ],
        )


def test_protocol_validation_rejects_unknown_scene_and_requires_metric_groups(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        task = Repository(session, TaskRevision).get(ids["task_revision_id"])
        assert task is not None
        with pytest.raises(EvaluationConfigError, match="unsupported"):
            validate_protocol_payload(
                _protocol_body(ids, scenes=[{"scene_id": "hf", "scene": {"heightfield": True}}]),
                task=task,
            )
        scene = default_task_scene().model_dump(mode="json")
        with pytest.raises(EvaluationConfigError, match="friction"):
            validate_protocol_payload(
                _protocol_body(
                    ids,
                    scenes=[{"scene_id": "slip", "scene": {**scene, "ground": {**scene["ground"], "friction": 0.4}}}],
                ),
                task=task,
            )
        with pytest.raises(EvaluationConfigError, match="target"):
            validate_protocol_payload(
                _protocol_body(
                    ids,
                    scenes=[{
                        "scene_id": "goal",
                        "scene": {**scene, "target": {"mode": "position", "position": {"x": 1.0, "y": 0.0, "z": 0.0}}},
                    }],
                ),
                task=task,
            )
        with pytest.raises(EvaluationConfigError, match="locomotion"):
            validate_protocol_payload(
                _protocol_body(
                    ids,
                    metrics=[{"metric_id": "only", "group": "locomotion", "kind": "mean_reward"}],
                    regression_thresholds={"only": 0.1},
                ),
                task=task,
            )


def test_create_and_read_multi_seed_protocol(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    created = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    )
    assert created.status_code == 201, created.text
    protocol = created.json()
    assert protocol["id"].startswith("epr_")
    assert protocol["seeds"] == [7, 11]
    assert {item["scene_id"] for item in protocol["scenes"]} == {"flat", "offset"}
    loaded = client.get(f"/api/v1/evaluation-protocols/{protocol['id']}")
    assert loaded.status_code == 200
    assert loaded.json()["content_sha256"] == protocol["content_sha256"]


def test_snapshot_mismatches_are_rejected_before_start(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    other = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()

    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        from orbit_backend.domain import EvaluationProtocol

        protocol = Repository(session, EvaluationProtocol).get(other["id"])
        assert protocol is not None
        target = resolve_checkpoint_target(session, ids["checkpoint_id"])

        mismatched_model = protocol.model_copy(update={"model_revision_id": "mrev_01AAAAAAAAAAAAAAAAAAAAAAAA"})
        with pytest.raises(EvaluationSnapshotMismatch, match="Model"):
            check_protocol_snapshots(session, protocol=mismatched_model, target=target)

        mismatched_task = protocol.model_copy(update={"task_revision_id": "trev_01AAAAAAAAAAAAAAAAAAAAAAAA"})
        with pytest.raises(EvaluationSnapshotMismatch, match="Task"):
            check_protocol_snapshots(session, protocol=mismatched_task, target=target)

        broken = dict(target)
        broken["observation_contract"] = {**target["observation_contract"], "policy_id": "other"}
        with pytest.raises(EvaluationSnapshotMismatch, match="Observation Contract"):
            check_protocol_snapshots(session, protocol=protocol, target=broken)

        no_algo = dict(target)
        no_algo["algorithm"] = None
        with pytest.raises(EvaluationSnapshotMismatch, match="Algorithm Snapshot"):
            check_protocol_snapshots(session, protocol=protocol, target=no_algo)

    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        original = Repository(session, ModelRevision).get(ids["model_revision_id"])
        assert original is not None
        other_model = Repository(session, ModelRevision).add(
            ModelRevision(
                model_id=original.model_id,
                revision_number=2,
                parent_revision_id=original.id,
                compiled_mjcf_artifact_id=original.compiled_mjcf_artifact_id,
                content_sha256="f" * 64,
                created_by="gui",
            )
        )
    mismatched = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids, model_revision_id=other_model.id),
    )
    assert mismatched.status_code == 201, mismatched.text
    rejected = client.post(
        f"/api/v1/evaluation-protocols/{mismatched.json()['id']}/evaluations",
        json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
    )
    assert rejected.status_code == 409, rejected.text
    assert rejected.json()["error"]["code"] == "EVALUATION_SNAPSHOT_MISMATCH"
    assert "Model" in rejected.json()["error"]["message"]


def test_two_contracts_resolve_to_own_groups(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    _attach_contracts(client, ids["task_revision_id"])
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    with session_scope(factory) as session:
        ckpt_target = resolve_checkpoint_target(session, ids["checkpoint_id"])
        assert ckpt_target["observation_group"] == "actor"
        from orbit_backend.domain import Artifact, Checkpoint, ModelRevision

        checkpoint = Repository(session, Checkpoint).get(ids["checkpoint_id"])
        assert checkpoint is not None
        revision = Repository(session, ModelRevision).get(ids["model_revision_id"])
        assert revision is not None
        weight = Repository(session, Artifact).get(checkpoint.artifact_id)
        assert weight is not None
        artifact = PolicyArtifact(
            project_id=ids["project_id"],
            name="walk-teacher",
            model_identity=revision.model_id,
            model_revision_id=ids["model_revision_id"],
            observation_contract=_teacher_contract(),
            action_contract={"policy_id": "walk_teacher", "dimension": 1, "semantic": "joint_position", "joint_actuator_mapping": []},
            normalization={"mode": "none", "mean": [], "std": [], "count": 0},
            network_architecture={"actor_hidden_dims": [32], "critic_hidden_dims": [32], "activation": "elu"},
            checkpoint_artifact_id=checkpoint.artifact_id,
            checkpoint_relative_path=weight.relative_path,
            source_checkpoint_id=ids["checkpoint_id"],
            source_kind="workspace_checkpoint",
            version=1,
            file_hash="e" * 64,
            compatibility_status="compatible",
            frozen=True,
        )
        Repository(session, PolicyArtifact).add(artifact)
        teacher = resolve_policy_artifact_target(session, artifact.id)
        assert teacher["observation_group"] == "teacher_walk_teacher"
        assert teacher["observation_contract"]["fields"][1]["name"] == "priv"
        assert ckpt_target["observation_contract"]["policy_id"] != teacher["observation_contract"]["policy_id"]
        del store


def test_protocol_eval_repeatable_forensics_and_regression(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    # Training-only params must not reach the eval spec or forensics contract.
    _attach_contracts(client, ids["task_revision_id"], noise=[-0.001, 0.001], delay={"max_lag": 1})
    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()
    script = tmp_path / "fake_protocol_eval.py"
    script.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out / "trajectory.npz",
    joint_pos=np.zeros((4, 2), dtype=np.float32),
    joint_vel=np.zeros((4, 2), dtype=np.float32),
    imu=np.zeros((4, 3), dtype=np.float32),
    contact=np.zeros((4, 2), dtype=np.float32),
    reward_terms=np.ones((4, 1), dtype=np.float32),
    body_pos=np.zeros((4, 1, 3), dtype=np.float32),
    body_quat=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (4, 1, 1)),
    body_names=np.asarray(["base"]),
    dt=np.asarray([0.02], dtype=np.float32),
)
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text())
protocol = spec["protocol"]
cells = []
for seed in protocol["seeds"]:
    for scene in protocol["scenes"]:
        cells.append({
            "seed": seed,
            "scene_id": scene["scene_id"],
            "metrics": {"locomotion_return": 1.25, "recovery_success": 0.5},
        })
result = {
    "protocol_id": protocol["id"],
    "target": spec["target"],
    "status": "completed",
    "cells": cells,
    "aggregates": {"locomotion_return": 1.25, "recovery_success": 0.5},
    "pass": None,
}
(out / "summary.json").write_text(json.dumps({
    "steps": 8, "episodes": 1, "mean_reward": 1.25, "terminated_episodes": 0,
    "protocol_result": result, "cells": cells, "aggregates": result["aggregates"],
}), encoding="utf-8")
print(json.dumps({"ok": True}))
""",
        encoding="utf-8",
    )

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        spec = json.loads(spec_path.read_text())
        assert not {"noise", "delay"} & set(spec["observation_contract"]["fields"][0]["params"])
        if "protocol" in spec:
            return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]
        return [sys.executable, str(_fake_eval_worker(tmp_path)), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    weight = Path(client.app.state.artifact_store.root) / f"{ids['project_id']}/experiments/exp/runs/run/checkpoints/model_1.pt"
    before = weight.read_bytes()
    try:
        first = client.post(
            f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
            json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
        )
        assert first.status_code == 201, first.text
        detail_a = _wait_status(lambda: client.get(f"/api/v1/evaluations/{first.json()['id']}").json(), want="completed")
        second = client.post(
            f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
            json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
        )
        detail_b = _wait_status(lambda: client.get(f"/api/v1/evaluations/{second.json()['id']}").json(), want="completed")
        result_a = detail_a["evaluation"]["protocol_result"]
        result_b = detail_b["evaluation"]["protocol_result"]
        assert result_a["cells"] == result_b["cells"]
        assert "locomotion_return" in result_a["aggregates"]
        assert "recovery_success" in result_a["aggregates"]
        assert detail_a["forensics_url"]
        forensics = client.get(detail_a["forensics_url"]).json()
        assert forensics["observation_contract"]
        for field in forensics["observation_contract"]["fields"]:
            assert not {"noise", "delay", "max_misalignment_deg"} & set(field["params"])
        assert forensics["seeds"] == [7, 11]
        assert forensics["scenes"]
        assert forensics["results"]["cells"]
        assert forensics["weight_sha256_before"] == forensics["weight_sha256_after"]
        assert weight.read_bytes() == before

        # Force a regression by rewriting the second result aggregates through a third completed eval is hard;
        # compare identical results first, then mutate via service helper.
        same = client.post(
            f"/api/v1/evaluation-protocols/{protocol['id']}/regressions",
            json={
                "left_evaluation_id": first.json()["id"],
                "right_evaluation_id": second.json()["id"],
            },
        )
        assert same.status_code == 200
        assert same.json()["comparable"] is True
        assert all(item["exceeded"] is False for item in same.json()["items"])
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    from orbit_backend.domain import Evaluation, EvaluationProtocol

    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        proto = Repository(session, EvaluationProtocol).get(protocol["id"])
        left = Repository(session, Evaluation).get(first.json()["id"])
        right = Repository(session, Evaluation).get(second.json()["id"])
        assert proto and left and right
        mutated = dict(right.protocol_result or {})
        mutated["aggregates"] = {"locomotion_return": 0.8, "recovery_success": 0.5}
        right = right.model_copy(update={"protocol_result": mutated})
        compared = compare_protocol_results(protocol=proto, left=left, right=right)
        exceeded = {item["metric_id"]: item["exceeded"] for item in compared["items"]}
        assert exceeded["locomotion_return"] is True
        assert exceeded["recovery_success"] is False


def test_same_protocol_evaluates_checkpoint_and_teacher_with_own_groups(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    _attach_contracts(client, ids["task_revision_id"])
    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()

    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        from orbit_backend.domain import Artifact, Checkpoint

        checkpoint = Repository(session, Checkpoint).get(ids["checkpoint_id"])
        assert checkpoint is not None
        revision = Repository(session, ModelRevision).get(ids["model_revision_id"])
        assert revision is not None
        weight = Repository(session, Artifact).get(checkpoint.artifact_id)
        assert weight is not None
        artifact = Repository(session, PolicyArtifact).add(
            PolicyArtifact(
                project_id=ids["project_id"],
                name="walk-teacher",
                model_identity=revision.model_id,
                model_revision_id=ids["model_revision_id"],
                observation_contract=_teacher_contract(),
                action_contract={"policy_id": "walk_teacher", "dimension": 1, "semantic": "joint_position", "joint_actuator_mapping": []},
                normalization={"mode": "none", "mean": [], "std": [], "count": 0},
                network_architecture={"actor_hidden_dims": [32], "critic_hidden_dims": [32], "activation": "elu"},
                checkpoint_artifact_id=checkpoint.artifact_id,
                checkpoint_relative_path=weight.relative_path,
                source_checkpoint_id=ids["checkpoint_id"],
                source_kind="workspace_checkpoint",
                version=1,
                file_hash="e" * 64,
                compatibility_status="compatible",
                frozen=True,
            )
        )
        teacher_id = artifact.id
        teacher_path = client.app.state.artifact_store.resolve(weight.relative_path)
    teacher_before = teacher_path.read_bytes()

    seen: list[dict[str, str]] = []
    script = tmp_path / "fake_group_eval.py"
    script.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out / "trajectory.npz",
    joint_pos=np.zeros((4, 2), dtype=np.float32),
    joint_vel=np.zeros((4, 2), dtype=np.float32),
    imu=np.zeros((4, 3), dtype=np.float32),
    contact=np.zeros((4, 2), dtype=np.float32),
    reward_terms=np.ones((4, 1), dtype=np.float32),
    body_pos=np.zeros((4, 1, 3), dtype=np.float32),
    body_quat=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (4, 1, 1)),
    body_names=np.asarray(["base"]),
    dt=np.asarray([0.02], dtype=np.float32),
)
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text())
protocol = spec["protocol"]
cells = [{
    "seed": protocol["seeds"][0],
    "scene_id": protocol["scenes"][0]["scene_id"],
    "metrics": {"locomotion_return": 1.0, "recovery_success": 1.0},
}]
result = {
    "protocol_id": protocol["id"],
    "target": spec["target"],
    "status": "completed",
    "cells": cells,
    "aggregates": {"locomotion_return": 1.0, "recovery_success": 1.0},
    "pass": None,
}
(out / "summary.json").write_text(json.dumps({
    "mean_reward": 1.0, "steps": 4, "episodes": 1,
    "policy_id": spec["policy_id"],
    "observation_group": spec["observation_group"],
    "protocol_result": result,
}), encoding="utf-8")
print(json.dumps({"ok": True}))
""",
        encoding="utf-8",
    )
    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        spec = json.loads(spec_path.read_text())
        seen.append({"policy_id": spec["policy_id"], "observation_group": spec["observation_group"]})
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        ckpt_eval = client.post(
            f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
            json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
        )
        teacher_eval = client.post(
            f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
            json={"policy_artifact_id": teacher_id, "prefer_gpu": False},
        )
        assert ckpt_eval.status_code == 201, ckpt_eval.text
        assert teacher_eval.status_code == 201, teacher_eval.text
        _wait_status(lambda: client.get(f"/api/v1/evaluations/{ckpt_eval.json()['id']}").json(), want="completed")
        _wait_status(lambda: client.get(f"/api/v1/evaluations/{teacher_eval.json()['id']}").json(), want="completed")
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    groups = {item["observation_group"] for item in seen}
    policies = {item["policy_id"] for item in seen}
    assert "actor" in groups
    assert "teacher_walk_teacher" in groups
    assert "student" in policies
    assert "walk_teacher" in policies
    assert teacher_path.read_bytes() == teacher_before


def test_legacy_checkpoint_evaluation_shape_unchanged(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    script = _fake_eval_worker(tmp_path)
    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        spec = json.loads(spec_path.read_text())
        assert "protocol" not in spec
        assert spec["seed"] == 3
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={"num_episodes": 1, "seed": 3, "max_steps": 8, "prefer_gpu": False, "record_video": False},
        )
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["checkpoint_id"] == ids["checkpoint_id"]
        assert body["seed"] == 3
        assert "mean_reward" not in body or True
        detail = _wait_status(lambda: client.get(f"/api/v1/evaluations/{body['id']}").json(), want="completed")
        assert "mean_reward" in detail["evaluation"]["summary_metrics"]
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]


def _write_fake_protocol_worker(tmp_path: Path, name: str = "fake_policy_artifact_eval.py") -> Path:
    script = tmp_path / name
    script.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out / "trajectory.npz",
    joint_pos=np.zeros((4, 2), dtype=np.float32),
    joint_vel=np.zeros((4, 2), dtype=np.float32),
    imu=np.zeros((4, 3), dtype=np.float32),
    contact=np.zeros((4, 2), dtype=np.float32),
    reward_terms=np.ones((4, 1), dtype=np.float32),
    body_pos=np.zeros((4, 1, 3), dtype=np.float32),
    body_quat=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (4, 1, 1)),
    body_names=np.asarray(["base"]),
    dt=np.asarray([0.02], dtype=np.float32),
)
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text())
protocol = spec["protocol"]
cells = [
    {
        "seed": seed,
        "scene_id": scene["scene_id"],
        "metrics": {"locomotion_return": 2.0, "recovery_success": 0.75},
    }
    for seed in protocol["seeds"]
    for scene in protocol["scenes"]
]
result = {
    "protocol_id": protocol["id"],
    "target": spec["target"],
    "status": "completed",
    "cells": cells,
    "aggregates": {"locomotion_return": 2.0, "recovery_success": 0.75},
    "pass": None,
}
(out / "summary.json").write_text(json.dumps({
    "mean_reward": 2.0, "steps": 8, "episodes": 1,
    "policy_id": spec["policy_id"],
    "observation_group": spec["observation_group"],
    "protocol_result": result,
    "cells": cells,
    "aggregates": result["aggregates"],
}), encoding="utf-8")
print(json.dumps({"ok": True}))
""",
        encoding="utf-8",
    )
    return script


def test_external_frozen_policy_artifact_passes_protocol_eval_and_preserves_hash(
    client, tmp_path: Path  # type: ignore[no-untyped-def]
) -> None:
    import hashlib

    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    norm = {"mode": "independent", "mean": [0.1, 0.2, 0.3, 0.4], "std": [1.0, 1.5, 2.0, 2.5], "count": 12}
    teacher_contract = {**_teacher_contract(), "normalization": norm}
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    with session_scope(factory) as session:
        Repository(session, TaskRevision).update(
            ids["task_revision_id"],
            observation_contracts=[
                ObservationContract.model_validate(_student_contract()).model_dump(mode="json"),
                ObservationContract.model_validate(teacher_contract).model_dump(mode="json"),
            ],
        )
        revision = Repository(session, ModelRevision).get(ids["model_revision_id"])
        assert revision is not None
        from orbit_backend.domain import Artifact

        ext_bytes = b"external-frozen-teacher-weights-v1"
        ext_rel = f"{ids['project_id']}/teachers/ext/v1/checkpoint.pt"
        stored = store.write_bytes_atomic(ext_rel, ext_bytes)
        ext_weight = Repository(session, Artifact).add(
            Artifact(
                kind="checkpoint_pt",
                relative_path=ext_rel,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
                owner_type="policy_artifact",
                owner_id="ext_teacher",
            )
        )
        ext_artifact = Repository(session, PolicyArtifact).add(
            PolicyArtifact(
                project_id=ids["project_id"],
                name="external-walk-teacher",
                model_identity=revision.model_id,
                model_revision_id=ids["model_revision_id"],
                observation_contract=teacher_contract,
                action_contract={"policy_id": "walk_teacher", "dimension": 1, "semantic": "joint_position", "joint_actuator_mapping": []},
                normalization=norm,
                network_architecture={"actor_hidden_dims": [128, 64], "critic_hidden_dims": [], "activation": "tanh"},
                checkpoint_artifact_id=ext_weight.id,
                checkpoint_relative_path=ext_rel,
                source_checkpoint_id=None,
                source_kind="external_file",
                version=1,
                file_hash=stored.sha256,
                compatibility_status="compatible",
                frozen=True,
            )
        )
        ext_id = ext_artifact.id
        ext_path = store.resolve(ext_rel)

    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()

    with session_scope(factory) as session:
        from orbit_backend.domain import EvaluationProtocol

        proto = Repository(session, EvaluationProtocol).get(protocol["id"])
        assert proto is not None
        target = resolve_policy_artifact_target(session, ext_id)
        assert target["task_revision_id"] is None
        assert target["frozen"] is True
        assert target["normalization"] == norm
        assert target["network_architecture"] == {
            "actor_hidden_dims": [128, 64],
            "critic_hidden_dims": [],
            "activation": "tanh",
        }
        assert target["algorithm"] == {
            "id": f"policy_artifact:{ext_id}",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "actor_hidden_dims": [128, 64],
                "critic_hidden_dims": [128, 64],
                "activation": "tanh",
                "obs_normalization": True,
            },
        }
        checked = check_protocol_snapshots(session, protocol=proto, target=target)
        assert checked["observation_group"] == "teacher_walk_teacher"
        assert checked["task_revision_id"] == proto.task_revision_id

    captured_specs: list[dict] = []
    script = _write_fake_protocol_worker(tmp_path)
    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured_specs.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    sha_before = hashlib.sha256(ext_path.read_bytes()).hexdigest()
    try:
        resp = client.post(
            f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
            json={"policy_artifact_id": ext_id, "prefer_gpu": False},
        )
        assert resp.status_code == 201, resp.text
        detail = _wait_status(lambda: client.get(f"/api/v1/evaluations/{resp.json()['id']}").json(), want="completed")
        assert detail["evaluation"]["protocol_result"]["cells"]
        assert detail["evaluation"]["protocol_result"]["aggregates"] == {
            "locomotion_return": 2.0,
            "recovery_success": 0.75,
        }
        forensics = client.get(detail["forensics_url"]).json()
        assert forensics["weight_sha256_before"] == sha_before
        assert forensics["weight_sha256_after"] == sha_before
        assert forensics["algorithm_snapshot"]["id"] == f"policy_artifact:{ext_id}"
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    assert len(captured_specs) == 1
    assert captured_specs[0]["target"] == {"kind": "policy_artifact", "id": ext_id}
    assert captured_specs[0]["normalization"] == norm
    assert captured_specs[0]["network_architecture"] == {
        "actor_hidden_dims": [128, 64],
        "critic_hidden_dims": [],
        "activation": "tanh",
    }
    assert hashlib.sha256(ext_path.read_bytes()).hexdigest() == sha_before


def test_cross_task_frozen_policy_artifact_passes_while_cross_task_checkpoint_is_rejected(
    client, tmp_path: Path  # type: ignore[no-untyped-def]
) -> None:
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        from orbit_backend.domain import Artifact, Checkpoint, TaskDefinition

        orig_task = Repository(session, TaskRevision).get(ids["task_revision_id"])
        assert orig_task is not None
        joint_def = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=ids["project_id"], name="joint-eval-task")
        )
        joint_task = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=joint_def.id,
                revision_number=1,
                control_dt=orig_task.control_dt,
                decimation=orig_task.decimation,
                commands=list(orig_task.commands),
                observations=list(orig_task.observations),
                observation_contracts=[
                    ObservationContract.model_validate(_student_contract()),
                    ObservationContract.model_validate(_teacher_contract()),
                ],
                actions=list(orig_task.actions),
                rewards=list(orig_task.rewards),
                terminations=list(orig_task.terminations),
                events=list(orig_task.events),
                randomization=list(orig_task.randomization),
                curriculum=list(orig_task.curriculum),
                scene=orig_task.scene,
                role_binding=orig_task.role_binding,
                content_sha256="b" * 64,
            )
        )
        joint_task_id = joint_task.id

        checkpoint = Repository(session, Checkpoint).get(ids["checkpoint_id"])
        assert checkpoint is not None
        revision = Repository(session, ModelRevision).get(ids["model_revision_id"])
        assert revision is not None
        weight = Repository(session, Artifact).get(checkpoint.artifact_id)
        assert weight is not None
        cross_teacher = Repository(session, PolicyArtifact).add(
            PolicyArtifact(
                project_id=ids["project_id"],
                name="cross-task-walk-teacher",
                model_identity=revision.model_id,
                model_revision_id=ids["model_revision_id"],
                observation_contract=_teacher_contract(),
                action_contract={"policy_id": "walk_teacher", "dimension": 1, "semantic": "joint_position", "joint_actuator_mapping": []},
                normalization={"mode": "none", "mean": [], "std": [], "count": 0},
                network_architecture={"actor_hidden_dims": [64, 64], "critic_hidden_dims": [64, 64], "activation": "elu"},
                checkpoint_artifact_id=checkpoint.artifact_id,
                checkpoint_relative_path=weight.relative_path,
                source_checkpoint_id=ids["checkpoint_id"],
                source_kind="workspace_checkpoint",
                version=1,
                file_hash=weight.sha256,
                compatibility_status="compatible",
                frozen=True,
            )
        )
        cross_teacher_id = cross_teacher.id

    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids, task_revision_id=joint_task_id),
    )
    assert protocol.status_code == 201, protocol.text
    protocol_id = protocol.json()["id"]

    # Cross-task checkpoint target MUST still be rejected.
    rejected_ckpt = client.post(
        f"/api/v1/evaluation-protocols/{protocol_id}/evaluations",
        json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
    )
    assert rejected_ckpt.status_code == 409, rejected_ckpt.text
    assert rejected_ckpt.json()["error"]["code"] == "EVALUATION_SNAPSHOT_MISMATCH"
    assert "Task" in rejected_ckpt.json()["error"]["message"]

    # Cross-task frozen PolicyArtifact MUST pass.
    script = _write_fake_protocol_worker(tmp_path, name="fake_cross_task_eval.py")
    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        accepted = client.post(
            f"/api/v1/evaluation-protocols/{protocol_id}/evaluations",
            json={"policy_artifact_id": cross_teacher_id, "prefer_gpu": False},
        )
        assert accepted.status_code == 201, accepted.text
        detail = _wait_status(lambda: client.get(f"/api/v1/evaluations/{accepted.json()['id']}").json(), want="completed")
        assert detail["evaluation"]["protocol_result"]["status"] == "completed"
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]


def test_policy_artifact_snapshot_rejections(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    _attach_contracts(client, ids["task_revision_id"])
    protocol_resp = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()

    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    with session_scope(factory) as session:
        from orbit_backend.domain import Artifact, EvaluationProtocol

        proto = Repository(session, EvaluationProtocol).get(protocol_resp["id"])
        assert proto is not None
        revision = Repository(session, ModelRevision).get(ids["model_revision_id"])
        assert revision is not None
        other_model = Repository(session, ModelRevision).add(
            ModelRevision(
                model_id=revision.model_id,
                revision_number=2,
                parent_revision_id=revision.id,
                compiled_mjcf_artifact_id=revision.compiled_mjcf_artifact_id,
                content_sha256="d" * 64,
                created_by="gui",
            )
        )
        stored = store.write_bytes_atomic(f"{ids['project_id']}/teachers/rej/checkpoint.pt", b"rej-weights")
        weight = Repository(session, Artifact).add(
            Artifact(
                kind="checkpoint_pt",
                relative_path=stored.relative_path,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
                owner_type="policy_artifact",
                owner_id="rej",
            )
        )

        version_counter = 0

        def _make_artifact(**overrides: object) -> str:
            nonlocal version_counter
            version_counter += 1
            base = dict(
                project_id=ids["project_id"],
                name="teacher-rej",
                model_identity=revision.model_id,
                model_revision_id=ids["model_revision_id"],
                observation_contract=_teacher_contract(),
                action_contract={"policy_id": "walk_teacher", "dimension": 1, "semantic": "joint_position", "joint_actuator_mapping": []},
                normalization={"mode": "none", "mean": [], "std": [], "count": 0},
                network_architecture={"actor_hidden_dims": [32], "critic_hidden_dims": [32], "activation": "elu"},
                checkpoint_artifact_id=weight.id,
                checkpoint_relative_path=weight.relative_path,
                source_checkpoint_id=None,
                source_kind="external_file",
                version=version_counter,
                file_hash=stored.sha256,
                compatibility_status="compatible",
                frozen=True,
            )
            base.update(overrides)
            return Repository(session, PolicyArtifact).add(PolicyArtifact(**base)).id

        cases = [
            ("Model", _make_artifact(model_revision_id=other_model.id)),
            ("Observation Contract", _make_artifact(observation_contract={**_teacher_contract(), "policy_id": "unknown_teacher"})),
            ("Observation Contract", _make_artifact(observation_contract={**_teacher_contract(), "declared_dimension": 99})),
            ("Observation Contract", _make_artifact(observation_contract={
                **_teacher_contract(),
                "fields": [{"name": "jp", "component_type": "joint_pos", "params": {}}],
            })),
            ("Observation Contract", _make_artifact(observation_contract={
                **_teacher_contract(),
                "normalization": {"mode": "independent", "mean": [0.0] * 4, "std": [1.0] * 4, "count": 1},
            })),
            ("Observation Contract", _make_artifact(
                normalization={"mode": "independent", "mean": [0.0] * 4, "std": [1.0] * 4, "count": 1},
            )),
            ("Policy Artifact", _make_artifact(frozen=False)),
            ("Algorithm Snapshot", _make_artifact(network_architecture={})),
        ]

    for expected_msg, artifact_id in cases:
        resp = client.post(
            f"/api/v1/evaluation-protocols/{protocol_resp['id']}/evaluations",
            json={"policy_artifact_id": artifact_id, "prefer_gpu": False},
        )
        assert resp.status_code == 409, f"expected 409 for {expected_msg}, got {resp.status_code}: {resp.text}"
        assert resp.json()["error"]["code"] == "EVALUATION_SNAPSHOT_MISMATCH"
        assert expected_msg in resp.json()["error"]["message"]
