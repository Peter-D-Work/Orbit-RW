"""Resumable protocol evaluations and scene inheritance (ORW-68)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.exc import IntegrityError

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Evaluation, EvaluationProtocol, TaskDefinition, TaskRevision
from orbit_backend.evaluation.errors import EvaluationConfigError
from orbit_backend.evaluation.protocol import protocol_content_sha256, validate_protocol_payload
from orbit_backend.tasks.scene import default_task_scene, scene_to_hash_dict
from test_evaluation_api import _seed_checkpoint, _wait_status
from test_evaluation_protocol import _protocol_body

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")

LEGACY_PROTOCOL_RAW_HASH = "b276a2fa2f321a588e2c21fe984f5c04d3f1869ff8d5e331eb5963ea7605d4ec"
LEGACY_PROTOCOL_VALIDATED_HASH = "3085df02eda77d5e00816332868a4f2a31365f8ea48022bce2604c4dc0e81113"


def _legacy_payload(ids: dict[str, str]) -> dict[str, Any]:
    return {
        "name": "legacy-pinned",
        "model_revision_id": "mrev_01AAAAAAAAAAAAAAAAAAAAAAAA",
        "task_revision_id": "trev_01AAAAAAAAAAAAAAAAAAAAAAAA",
        "seeds": [7, 11],
        "scenes": [{"scene_id": "flat", "scene": scene_to_hash_dict(default_task_scene())}],
        "num_episodes": 1,
        "max_steps": 8,
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
        "regression_thresholds": {"locomotion_return": 0.1, "recovery_success": 0.05},
        "pass_criteria": None,
    }


def test_legacy_protocol_content_hash_is_pinned() -> None:
    payload = _legacy_payload({})
    assert protocol_content_sha256(payload) == LEGACY_PROTOCOL_RAW_HASH
    # Same payload through the validator (legacy protocol without inherit_task_scene).
    ids = {
        "model_revision_id": "mrev_01AAAAAAAAAAAAAAAAAAAAAAAA",
        "task_revision_id": "trev_01AAAAAAAAAAAAAAAAAAAAAAAA",
    }
    task = TaskRevision(
        task_id="tsk_01AAAAAAAAAAAAAAAAAAAAAAAA",
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        content_sha256="a" * 64,
    )
    body = validate_protocol_payload(_legacy_payload(ids), task=task)
    assert body["content_sha256"] == LEGACY_PROTOCOL_VALIDATED_HASH
    assert "inherit_task_scene" not in body["scenes"][0]


def _task_with_actuators(client) -> dict[str, str]:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=ids["project_id"], name="actuator-walk")
        )
        scene = default_task_scene().model_dump(mode="json")
        scene["ground"] = {**scene["ground"], "size_x": 8.0}
        scene["robot_init"] = {
            **scene["robot_init"],
            "position": {**scene["robot_init"]["position"], "z": 0.42},
        }
        scene["actuator_models"] = [
            {"name": "hip_servo", "target_names_expr": ["hip"], "kind": "xml"}
        ]
        trev = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                observations=[{"name": "jp", "component_type": "joint_pos", "params": {}}],
                actions=[{"name": "act", "component_type": "joint_position", "params": {}}],
                rewards=[{"name": "r", "component_type": "constant_reward", "params": {"value": 1.0}}],
                scene=scene,
                role_binding={
                    "base_body": "base",
                    "controlled_joints": [],
                    "actuators": ["m1"],
                    "contact_bodies": [],
                    "pose_sensors": [],
                    "target_sites": [],
                },
                content_sha256="c" * 64,
            )
        )
    return {
        "project_id": ids["project_id"],
        "model_revision_id": ids["model_revision_id"],
        "task_revision_id": trev.id,
    }


def test_protocol_scene_inheritance_and_omission_validation(client) -> None:  # type: ignore[no-untyped-def]
    ids = _task_with_actuators(client)
    default_scene = scene_to_hash_dict(default_task_scene())
    body = _protocol_body(ids, scenes=[{"scene_id": "flat", "scene": default_scene}])
    rejected = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=body,
    )
    assert rejected.status_code == 400, rejected.text
    error = rejected.json()["error"]
    assert error["code"] == "EVALUATION_CONFIG"
    assert "actuator_models" in error["message"]
    assert "inherit_task_scene" in error["message"]

    omitted_ground = {key: value for key, value in default_scene.items() if key != "ground"}
    rejected_ground = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids, scenes=[{"scene_id": "flat", "scene": omitted_ground}]),
    )
    assert rejected_ground.status_code == 400, rejected_ground.text
    assert "ground" in rejected_ground.json()["error"]["message"]
    assert "actuator_models" in rejected_ground.json()["error"]["message"]

    inherited = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(
            ids,
            scenes=[
                {
                    "scene_id": "offset",
                    "scene": {"robot_init": {"position": {"x": 0.1}}},
                    "inherit_task_scene": True,
                }
            ],
        ),
    )
    assert inherited.status_code == 201, inherited.text
    protocol = inherited.json()
    scene_entry = protocol["scenes"][0]
    assert scene_entry["inherit_task_scene"] is True
    # Inherited from the task scene, overridden only where the protocol scene asked.
    inherited_actuators = scene_entry["scene"]["actuator_models"]
    assert len(inherited_actuators) == 1
    assert inherited_actuators[0]["name"] == "hip_servo"
    assert inherited_actuators[0]["target_names_expr"] == ["hip"]
    assert inherited_actuators[0]["kind"] == "xml"
    assert scene_entry["scene"]["ground"]["size_x"] == 8.0
    assert scene_entry["scene"]["robot_init"]["position"]["x"] == 0.1
    assert scene_entry["scene"]["robot_init"]["position"]["z"] == 0.42

    # Explicit null clears an optional section instead of silently dropping it.
    cleared_scene = {
        **default_scene,
        "ground": {**default_scene["ground"], "size_x": 8.0},
        "actuator_models": None,
    }
    cleared = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(
            ids,
            name="cleared-ok",
            scenes=[{"scene_id": "flat", "scene": cleared_scene}],
        ),
    )
    assert cleared.status_code == 201, cleared.text
    assert "actuator_models" not in cleared.json()["scenes"][0]["scene"]
    assert "inherit_task_scene" not in cleared.json()["scenes"][0]

    top_level = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(
            ids,
            name="top-level-inherit",
            inherit_task_scene=True,
            scenes=[{"scene_id": "top", "scene": {"robot_init": {"position": {"y": 0.2}}}}],
        ),
    )
    assert top_level.status_code == 201, top_level.text
    top_entry = top_level.json()["scenes"][0]
    assert top_entry["inherit_task_scene"] is True
    assert top_entry["scene"]["actuator_models"][0]["name"] == "hip_servo"
    assert top_entry["scene"]["robot_init"]["position"]["y"] == 0.2
    assert top_entry["scene"]["robot_init"]["position"]["z"] == 0.42

    invalid_flag = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(
            ids,
            name="bad-flag",
            scenes=[{"scene_id": "flat", "scene": default_scene, "inherit_task_scene": "yes"}],
        ),
    )
    assert invalid_flag.status_code == 400
    assert "inherit_task_scene" in invalid_flag.json()["error"]["message"]


def _cell_key(seed: int, scene_id: str) -> str:
    import hashlib

    return f"{seed}_{hashlib.sha1(scene_id.encode('utf-8')).hexdigest()[:12]}"


def _write_cell_worker(tmp_path: Path, counter: Path, crash_once: bool) -> Path:
    script = tmp_path / "fake_cell_eval.py"
    script.write_text(
        """
import hashlib, json, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text())
protocol = spec["protocol"]
cells_dir = out / "cells"
cells_dir.mkdir(parents=True, exist_ok=True)
counter = Path(COUNTER)
crash_once = CRASH_ONCE

def key(seed, scene_id):
    return f"{seed}_{hashlib.sha1(scene_id.encode()).hexdigest()[:12]}"

cells = []
computed = []
reused = 0
for seed in protocol["seeds"]:
    for scene in protocol["scenes"]:
        k = key(seed, scene["scene_id"])
        path = cells_dir / f"{k}.json"
        if path.is_file():
            payload = json.loads(path.read_text())
            if payload.get("protocol_content_sha256") == protocol["content_sha256"]:
                cells.append({"seed": seed, "scene_id": scene["scene_id"], "metrics": payload["metrics"]})
                reused += 1
                continue
        metrics = {"locomotion_return": float(seed) + 1.0, "recovery_success": 0.5}
        cells.append({"seed": seed, "scene_id": scene["scene_id"], "metrics": metrics})
        path.write_text(json.dumps({
            "status": "completed", "seed": seed, "scene_id": scene["scene_id"],
            "metrics": metrics, "protocol_content_sha256": protocol["content_sha256"],
        }))
        np.savez_compressed(cells_dir / f"{k}.npz", dt=np.asarray([0.02], dtype=np.float32))
        computed.append(f"{seed}_{scene['scene_id']}")
        with counter.open("a", encoding="utf-8") as handle:
            handle.write(f"{seed}_{scene['scene_id']}\\n")
        flag = counter.with_suffix(".flag")
        if crash_once and not flag.exists():
            flag.write_text("1")
            raise SystemExit(1)

np.savez_compressed(out / "trajectory.npz", dt=np.asarray([0.02], dtype=np.float32))
metric_ids = [m["metric_id"] for m in protocol["metrics"]]
aggregates = {
    mid: sum(float(c["metrics"][mid]) for c in cells) / len(cells) for mid in metric_ids
}
protocol_result = {
    "protocol_id": protocol["id"],
    "target": spec.get("target"),
    "status": "completed",
    "cells": cells,
    "aggregates": aggregates,
    "pass": None,
}
if reused:
    protocol_result["resumed"] = {"reused_cells": reused, "computed_cells": len(computed)}
summary = {
    "steps": 8, "episodes": 1, "mean_reward": 1.0, "terminated_episodes": 0,
    "protocol_result": protocol_result, "cells": cells, "aggregates": aggregates,
}
if reused:
    summary["resumed"] = {"reused_cells": reused, "computed_cells": len(computed)}
(out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
print(json.dumps({"ok": True, "computed": computed, "reused": reused}))
""".replace("COUNTER", repr(str(counter))).replace("CRASH_ONCE", "True" if crash_once else "False"),
        encoding="utf-8",
    )
    return script


def test_protocol_evaluation_resume_after_failure_reuses_completed_cells(
    client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()
    counter = tmp_path / "computed.log"
    script = _write_cell_worker(tmp_path, counter, crash_once=True)

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        spec = json.loads(spec_path.read_text())
        if "protocol" not in spec:
            return [sys.executable, "-c", "raise SystemExit(1)"]
        assert spec["protocol"]["content_sha256"]
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    monkeypatch.setattr(service_mod.EvaluationService, "_build_engine_argv", _argv)
    first = client.post(
        f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
        json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
    )
    assert first.status_code == 201, first.text
    first_id = first.json()["id"]
    failed = _wait_status(
        lambda: client.get(f"/api/v1/evaluations/{first_id}").json(), want="failed"
    )
    assert failed["evaluation"]["summary_metrics"]["resumable"] is True
    work = Path(client.app.state.settings.artifacts_root) / ids["project_id"] / "evaluations" / first_id / "work"
    persisted = list((work / "cells").glob("*.json"))
    assert len(persisted) == 1
    assert counter.read_text(encoding="utf-8").split() == ["7_flat"]

    resumed = client.post(
        f"/api/v1/evaluations/{first_id}/resume",
        json={"prefer_gpu": False},
    )
    assert resumed.status_code == 201, resumed.text
    resumed_body = resumed.json()
    resumed_id = resumed_body["id"]
    assert resumed_id != first_id
    assert resumed_body["resumed_from_evaluation_id"] == first_id
    completed = _wait_status(
        lambda: client.get(f"/api/v1/evaluations/{resumed_id}").json(), want="completed"
    )
    evaluation = completed["evaluation"]
    assert evaluation["resumed_from_evaluation_id"] == first_id
    result = evaluation["protocol_result"]
    assert len(result["cells"]) == 4
    assert result["resumed_from_evaluation_id"] == first_id
    assert result["resumed"] == {"reused_cells": 1, "computed_cells": 3}
    # First cell was reused, only the remaining three were computed.
    assert counter.read_text(encoding="utf-8").split() == [
        "7_flat",
        "7_offset",
        "11_flat",
        "11_offset",
    ]
    forensics = client.get(completed["forensics_url"]).json()
    assert forensics["resumed_from_evaluation_id"] == first_id
    audits = client.get("/api/v1/audit-logs?tool=resume_evaluation").json()
    assert any(row["diff_summary"]["evaluation_id"] == resumed_id for row in audits)

    # Completed evaluation cannot be resumed again; non-protocol rows are rejected.
    again = client.post(f"/api/v1/evaluations/{resumed_id}/resume", json={"prefer_gpu": False})
    assert again.status_code == 409, again.text
    assert again.json()["error"]["code"] == "EVALUATION_CONFLICT"

    legacy = client.post(
        f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
        json={"num_episodes": 1, "seed": 1, "max_steps": 2, "prefer_gpu": False, "record_video": False},
    )
    assert legacy.status_code == 201, legacy.text
    legacy_id = legacy.json()["id"]
    _wait_status(lambda: client.get(f"/api/v1/evaluations/{legacy_id}").json(), want="failed")
    not_resumable = client.post(f"/api/v1/evaluations/{legacy_id}/resume", json={"prefer_gpu": False})
    assert not_resumable.status_code == 400, not_resumable.text
    assert not_resumable.json()["error"]["code"] == "EVALUATION_CONFIG"


def test_restart_marks_protocol_evaluation_interrupted_and_resumable(client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()
    state = client.app.state
    with session_scope(state.session_factory) as session:
        interrupted = Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=ids["checkpoint_id"],
                protocol_id=protocol["id"],
                num_episodes=1,
                seed=7,
                status="running",
                summary_metrics={},
            )
        )
    assert state.evaluation_orchestrator.mark_interrupted_on_startup() == 1
    with session_scope(state.session_factory) as session:
        row = Repository(session, Evaluation).get(interrupted.id)
        assert row is not None
        assert row.status == "interrupted"
        assert row.summary_metrics["resumable"] is True
        assert "failed" != row.status

    # Resuming the interrupted row launches a fresh evaluation that computes all cells.
    counter = tmp_path / "computed.log"
    script = _write_cell_worker(tmp_path, counter, crash_once=False)
    from orbit_backend.evaluation import service as service_mod

    monkeypatch.setattr(
        service_mod.EvaluationService,
        "_build_engine_argv",
        lambda self, *, module, spec_path, output_dir: [
            sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)
        ],
    )
    resumed = client.post(f"/api/v1/evaluations/{interrupted.id}/resume", json={"prefer_gpu": False})
    assert resumed.status_code == 201, resumed.text
    assert resumed.json()["resumed_from_evaluation_id"] == interrupted.id
    completed = _wait_status(
        lambda: client.get(f"/api/v1/evaluations/{resumed.json()['id']}").json(), want="completed"
    )
    assert len(completed["evaluation"]["protocol_result"]["cells"]) == 4
    assert counter.read_text(encoding="utf-8").split() == ["7_flat", "7_offset", "11_flat", "11_offset"]


def test_protocol_scene_id_pattern_blocks_path_traversal(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    default_scene = scene_to_hash_dict(default_task_scene())
    for bad in ("../escape", "a/b", "a..b", ".hidden", "bad id", "x" * 65):
        response = client.post(
            f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
            json=_protocol_body(
                ids,
                name=f"bad-{abs(hash(bad))}",
                scenes=[{"scene_id": bad, "scene": default_scene}],
            ),
        )
        assert response.status_code == 400, (bad, response.text)
        assert "scene_id" in response.json()["error"]["message"]
    safe = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(
            ids,
            name="safe-id",
            scenes=[{"scene_id": "flat-1_x.y", "scene": default_scene}],
        ),
    )
    assert safe.status_code == 201, safe.text


def test_multi_scene_inheritance_does_not_leak_and_spec_keeps_original_task_scene(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    scenes = [
        {
            "scene_id": "s0",
            "scene": {
                "terrain": {"kind": "plane"},
                "actuator_models": [
                    {"name": "hip_servo", "target_names_expr": ["hip"], "kind": "xml"}
                ],
            },
            "inherit_task_scene": True,
        },
        {
            "scene_id": "s1",
            "scene": {"robot_init": {"position": {"x": 0.1}}},
            "inherit_task_scene": True,
        },
        {
            "scene_id": "s2",
            "scene": {"terrain": None},
            "inherit_task_scene": True,
        },
    ]
    created = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids, name="multi-scene", scenes=scenes),
    )
    assert created.status_code == 201, created.text
    protocol = created.json()
    stored = {item["scene_id"]: item for item in protocol["scenes"]}
    assert all(item["inherit_task_scene"] is True for item in protocol["scenes"])
    assert stored["s0"]["scene"]["terrain"]["kind"] == "plane"
    assert stored["s0"]["scene"]["actuator_models"][0]["name"] == "hip_servo"
    assert "terrain" not in stored["s1"]["scene"]
    assert "actuator_models" not in stored["s1"]["scene"]
    assert "terrain" not in stored["s2"]["scene"]
    assert "actuator_models" not in stored["s2"]["scene"]

    jobs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        client.app.state.evaluation_orchestrator,
        "start_job",
        lambda **kwargs: jobs.append(kwargs),
    )
    from orbit_backend.evaluation import service as service_mod

    monkeypatch.setattr(
        service_mod.EvaluationService,
        "_build_engine_argv",
        lambda self, *, module, spec_path, output_dir: ["true"],
    )
    started = client.post(
        f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
        json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
    )
    assert started.status_code == 201, started.text
    spec = json.loads((Path(jobs[-1]["output_dir"]) / "eval_spec.json").read_text(encoding="utf-8"))
    original_task_scene = scene_to_hash_dict(default_task_scene())
    assert spec["task_revision"]["scene"] == original_task_scene
    assert "terrain" not in spec["task_revision"]["scene"]
    assert "actuator_models" not in spec["task_revision"]["scene"]
    spec_scenes = spec["protocol"]["scenes"]
    assert [item["scene_id"] for item in spec_scenes] == ["s0", "s1", "s2"]
    assert all("inherit_task_scene" not in item for item in spec_scenes)
    for item in spec_scenes:
        # The engine applies each spec scene as a complete per-cell scene, so the
        # engine-overlaid scene equals this stored protocol scene for every cell.
        assert item["scene"] == stored[item["scene_id"]]["scene"]


def test_resumed_from_running_claim_is_uniquely_indexed(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        source = Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=ids["checkpoint_id"],
                protocol_id=protocol["id"],
                num_episodes=1,
                seed=7,
                status="failed",
                summary_metrics={},
            )
        )
        running = Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=ids["checkpoint_id"],
                protocol_id=protocol["id"],
                resumed_from_evaluation_id=source.id,
                num_episodes=1,
                seed=7,
                status="running",
                summary_metrics={},
            )
        )
    source_id = source.id
    running_id = running.id
    with session_scope(factory) as session:
        with pytest.raises(IntegrityError):
            Repository(session, Evaluation).add(
                Evaluation(
                    checkpoint_id=ids["checkpoint_id"],
                    protocol_id=protocol["id"],
                    resumed_from_evaluation_id=source_id,
                    num_episodes=1,
                    seed=7,
                    status="running",
                    summary_metrics={},
                )
            )
        session.rollback()
    with session_scope(factory) as session:
        # Non-running rows do not hold the in-flight claim.
        Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=ids["checkpoint_id"],
                protocol_id=protocol["id"],
                resumed_from_evaluation_id=source_id,
                num_episodes=1,
                seed=7,
                status="failed",
                summary_metrics={},
            )
        )
        Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=ids["checkpoint_id"],
                protocol_id=protocol["id"],
                resumed_from_evaluation_id=source_id,
                num_episodes=1,
                seed=7,
                status="completed",
                summary_metrics={},
            )
        )
    conflict = client.post(
        f"/api/v1/evaluations/{source_id}/resume",
        json={"prefer_gpu": False},
    )
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()["error"]["code"] == "EVALUATION_CONFLICT"
    assert running_id


def test_concurrent_resume_integrity_error_maps_to_conflict(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    ).json()
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        source = Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=ids["checkpoint_id"],
                protocol_id=protocol["id"],
                num_episodes=1,
                seed=7,
                status="failed",
                summary_metrics={},
            )
        )
        source_id = source.id

    from orbit_backend.evaluation.service import EvaluationService

    original_get_protocol = EvaluationService.get_protocol
    inserted = {"done": False}

    def racing_get_protocol(self, protocol_id: str):  # type: ignore[no-untyped-def]
        protocol_row = original_get_protocol(self, protocol_id)
        if not inserted["done"]:
            # Simulate a competing resume inserting its running child after the
            # service pre-check passed but before this request's insert.
            inserted["done"] = True
            Repository(self._session, Evaluation).add(
                Evaluation(
                    checkpoint_id=ids["checkpoint_id"],
                    protocol_id=protocol_id,
                    resumed_from_evaluation_id=source_id,
                    num_episodes=1,
                    seed=7,
                    status="running",
                    summary_metrics={},
                )
            )
        return protocol_row

    monkeypatch.setattr(EvaluationService, "get_protocol", racing_get_protocol)
    response = client.post(
        f"/api/v1/evaluations/{source_id}/resume",
        json={"prefer_gpu": False},
    )
    assert inserted["done"] is True
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "EVALUATION_CONFLICT"
