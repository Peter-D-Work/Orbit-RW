"""Control-plane tests for PPO AlgorithmProfile validation and smoke_spec wiring (PET-70 / ORW-29).

Must never import ``orbit_engine_mjlab``, ``torch``, ``mjlab``, or ``warp``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    AlgorithmProfile,
    ExperimentRun,
    TaskComponentRef,
    TaskDefinition,
    TaskRevision,
)
from orbit_backend.tasks.scene import default_task_scene
from orbit_backend.training.capabilities import check_algorithm_profile

SHA = "e" * 64

MINIMAL_MJCF = """<mujoco model="ppo_profile_bot">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <freejoint name="root"/>
      <geom name="torso" type="box" size="0.1 0.1 0.05"/>
      <body name="leg" pos="0 0 -0.2">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip" type="hinge" axis="0 1 0" damping="0.5"/>
        <geom name="leg_geom" type="capsule" size="0.03 0.15"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_motor" joint="hip" gear="20"/>
  </actuator>
</mujoco>
"""


def _seed_experiment(
    client,
    *,
    algorithm_profile: AlgorithmProfile | None = None,
    num_envs: int = 32,
    max_iterations: int = 3,
    save_interval: int = 25,
) -> dict[str, str]:  # type: ignore[no-untyped-def]
    project = client.post("/api/v1/projects", json={"name": f"ppo-profile-proj-{algorithm_profile.id if algorithm_profile else 'default'}"}).json()
    project_id = project["id"]
    model_resp = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "bot"},
        files={"file": ("robot.xml", MINIMAL_MJCF.encode("utf-8"), "application/xml")},
    )
    assert model_resp.status_code == 201, model_resp.text
    model_body = model_resp.json()
    factory = client.app.state.session_factory

    algo_id = "ppo_default"
    with session_scope(factory) as session:
        if algorithm_profile is not None:
            Repository(session, AlgorithmProfile).add(algorithm_profile)
            algo_id = algorithm_profile.id

        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name="ppo_task")
        )
        trev = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                observations=[
                    TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["hip"]})
                ],
                actions=[
                    TaskComponentRef(
                        name="a", component_type="joint_position", params={"actuator_names": ["hip_motor"]}
                    )
                ],
                rewards=[
                    TaskComponentRef(
                        name="alive", component_type="constant_reward", params={"value": 1.0}, weight=1.0
                    )
                ],
                terminations=[
                    TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 100})
                ],
                scene=default_task_scene(),
                role_binding={
                    "base_body": "base",
                    "controlled_joints": ["hip"],
                    "actuators": ["hip_motor"],
                    "contact_bodies": [],
                    "pose_sensors": [],
                    "target_sites": [],
                },
                content_sha256=SHA,
            )
        )
        ids = {
            "project_id": project_id,
            "model_revision_id": model_body["revision_id"],
            "task_revision_id": trev.id,
        }

    exp_resp = client.post(
        f"/api/v1/projects/{project_id}/experiments",
        json={
            "name": "exp-ppo",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "algorithm_profile_id": algo_id,
            "num_envs": num_envs,
            "max_iterations": max_iterations,
            "save_interval": save_interval,
        },
    )
    assert exp_resp.status_code == 201, exp_resp.text
    ids["experiment_id"] = exp_resp.json()["id"]
    return ids


def test_check_algorithm_profile_accepts_default_and_partial_and_rejects_unknown() -> None:
    assert (
        check_algorithm_profile(
            {
                "id": "ppo_default",
                "algorithm": "rsl_rl_ppo",
                "hyperparameters": {
                    "learning_rate": 3e-4,
                    "num_steps_per_env": 24,
                    "clip_param": 0.2,
                },
            },
            save_interval=50,
        )
        is None
    )
    assert (
        check_algorithm_profile(
            {"id": "ppo_partial", "algorithm": "rsl_rl_ppo", "hyperparameters": {}},
            save_interval=10,
        )
        is None
    )

    for bad_key in ("num_mini_batches", "hidden_dims", "lr", "warm_start"):
        rej = check_algorithm_profile(
            {
                "id": "ppo_bad",
                "algorithm": "rsl_rl_ppo",
                "hyperparameters": {"learning_rate": 3e-4, bad_key: 0.99},
            }
        )
        assert rej is not None
        assert rej.code == "UNSUPPORTED_BY_ENGINE"
        assert rej.target == f"algorithm.hyperparameters.{bad_key}"

    rej_bool = check_algorithm_profile(
        {
            "id": "ppo_bool",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {"num_steps_per_env": True},
        }
    )
    assert rej_bool is not None
    assert rej_bool.code == "UNSUPPORTED_BY_ENGINE"
    assert rej_bool.target == "algorithm.hyperparameters.num_steps_per_env"


@pytest.mark.parametrize("kind", ["smoke", "train"])
def test_unknown_profile_key_rejected_before_engine_launch(client, monkeypatch, kind: str) -> None:  # type: ignore[no-untyped-def]
    bad_profile = AlgorithmProfile(
        id="ppo_unknown_key",
        algorithm="rsl_rl_ppo",
        hyperparameters={
            "learning_rate": 3e-4,
            "num_steps_per_env": 24,
            "clip_param": 0.2,
            "num_mini_batches": 4,
        },
    )
    ids = _seed_experiment(client, algorithm_profile=bad_profile)
    if kind == "train":
        with session_scope(client.app.state.session_factory) as session:
            Repository(session, ExperimentRun).add(
                ExperimentRun(
                    experiment_spec_id=ids["experiment_id"],
                    kind="smoke",
                    status="completed",
                    spec_snapshot={"project_id": ids["project_id"]},
                    dependency_versions={},
                    created_by="gui",
                )
            )

    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": kind, "created_by": "gui"},
    )
    assert resp.status_code == 201, resp.text
    run = resp.json()
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "UNSUPPORTED_BY_ENGINE"
    assert run["spec_snapshot"]["error"]["target"] == "algorithm.hyperparameters.num_mini_batches"
    assert started == [], "engine subprocess must never start when profile has unknown keys"

    result_path = Path(run["spec_snapshot"]["output_dir"]) / "result.json"
    assert result_path.is_file()
    disk = json.loads(result_path.read_text(encoding="utf-8"))
    assert disk["error"]["code"] == "UNSUPPORTED_BY_ENGINE"
    assert disk["error"]["target"] == "algorithm.hyperparameters.num_mini_batches"


@pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")
def test_smoke_and_train_write_algorithm_profile_and_save_interval_into_smoke_spec(
    client, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    custom_profile = AlgorithmProfile(
        id="ppo_custom",
        algorithm="rsl_rl_ppo",
        hyperparameters={
            "learning_rate": 1.5e-4,
            "num_steps_per_env": 32,
            "clip_param": 0.15,
            "num_learning_epochs": 4,
            "entropy_coef": 0.02,
            "gamma": 0.97,
            "lam": 0.9,
            "value_loss_coef": 0.5,
            "use_clipped_value_loss": False,
            "max_grad_norm": 0.5,
            "desired_kl": 0.02,
            "schedule": "fixed",
            "init_std": 0.25,
        },
    )
    ids = _seed_experiment(
        client,
        algorithm_profile=custom_profile,
        num_envs=32,
        max_iterations=4,
        save_interval=17,
    )

    worker = tmp_path / "ok_worker.py"
    worker.write_text(
        """
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
(out / "metrics.jsonl").write_text(
    json.dumps({"iteration": 1, "reward": 1.0, "episode_length": 5.0, "fps": 100.0}) + "\\n",
    encoding="utf-8",
)
(out / "result.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
""",
        encoding="utf-8",
    )

    from orbit_backend.training import service as training_service

    original = training_service.ExperimentService._build_engine_argv
    written_specs: list[dict[str, Any]] = []

    def _fake_build(self, *, spec_path: Path, output_dir: Path) -> list[str]:
        written_specs.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, str(worker), str(output_dir)]

    training_service.ExperimentService._build_engine_argv = _fake_build  # type: ignore[method-assign]
    try:
        smoke_resp = client.post(
            f"/api/v1/experiments/{ids['experiment_id']}/runs",
            json={"kind": "smoke", "created_by": "gui"},
        )
        assert smoke_resp.status_code == 201, smoke_resp.text
        smoke_id = smoke_resp.json()["id"]
        for _ in range(100):
            body = client.get(f"/api/v1/runs/{smoke_id}").json()
            if body["status"] == "completed":
                break
            time.sleep(0.05)
        assert body["status"] == "completed"

        train_resp = client.post(
            f"/api/v1/experiments/{ids['experiment_id']}/runs",
            json={"kind": "train", "created_by": "gui"},
        )
        assert train_resp.status_code == 201, train_resp.text
        train_id = train_resp.json()["id"]
        for _ in range(100):
            tbody = client.get(f"/api/v1/runs/{train_id}").json()
            if tbody["status"] == "completed":
                break
            time.sleep(0.05)
        assert tbody["status"] == "completed"
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]

    assert len(written_specs) == 2
    for spec_payload in written_specs:
        assert spec_payload["save_interval"] == 17
        assert spec_payload["algorithm"] == {
            "id": "ppo_custom",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "learning_rate": 1.5e-4,
                "num_steps_per_env": 32,
                "clip_param": 0.15,
                "num_learning_epochs": 4,
                "entropy_coef": 0.02,
                "gamma": 0.97,
                "lam": 0.9,
                "value_loss_coef": 0.5,
                "use_clipped_value_loss": False,
                "max_grad_norm": 0.5,
                "desired_kl": 0.02,
                "schedule": "fixed",
                "init_std": 0.25,
            },
        }


def test_approve_run_rejects_unknown_algorithm_key_and_writes_spec_on_valid_profile(
    client, monkeypatch, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(client, num_envs=512, max_iterations=100, save_interval=33)
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=ids["experiment_id"],
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )

    pending = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        headers={"X-Orbit-Actor": "mcp"},
        json={"kind": "train", "created_by": "mcp"},
    )
    assert pending.status_code == 201, pending.text
    pending_run = pending.json()
    assert pending_run["status"] == "pending_approval"
    token = next(i["approval_token"] for i in client.get("/api/v1/approvals").json() if i["run_id"] == pending_run["id"])

    # Mutate stored snapshot to simulate an unsupported hyperparameter key before approval.
    with session_scope(client.app.state.session_factory) as session:
        run_row = Repository(session, ExperimentRun).get(pending_run["id"])
        assert run_row is not None
        mutated = dict(run_row.spec_snapshot)
        mutated["algorithm"] = {
            "id": "ppo_default",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {"learning_rate": 3e-4, "num_mini_batches": 4},
        }
        Repository(session, ExperimentRun).update(pending_run["id"], spec_snapshot=mutated)

    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    approved = client.post(
        f"/api/v1/runs/{pending_run['id']}/approve",
        headers={"X-Orbit-Actor": "gui"},
        json={"actor": "gui", "approval_token": token},
    )
    assert approved.status_code == 200, approved.text
    body = approved.json()
    assert body["status"] == "failed"
    assert body["spec_snapshot"]["error"]["code"] == "UNSUPPORTED_BY_ENGINE"
    assert body["spec_snapshot"]["error"]["target"] == "algorithm.hyperparameters.num_mini_batches"
    assert started == []

    # Now create another pending run with valid profile and verify approve_run writes algorithm + save_interval.
    pending_ok = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        headers={"X-Orbit-Actor": "mcp"},
        json={"kind": "train", "created_by": "mcp"},
    ).json()
    token_ok = next(i["approval_token"] for i in client.get("/api/v1/approvals").json() if i["run_id"] == pending_ok["id"])

    approved_ok = client.post(
        f"/api/v1/runs/{pending_ok['id']}/approve",
        headers={"X-Orbit-Actor": "gui"},
        json={"actor": "gui", "approval_token": token_ok},
    )
    assert approved_ok.status_code == 200, approved_ok.text
    assert len(started) == 1
    out_dir = Path(approved_ok.json()["spec_snapshot"]["output_dir"])
    spec_payload = json.loads((out_dir / "smoke_spec.json").read_text(encoding="utf-8"))
    assert spec_payload["save_interval"] == 33
    assert spec_payload["algorithm"]["hyperparameters"] == {
        "learning_rate": 3e-4,
        "num_steps_per_env": 24,
        "clip_param": 0.2,
    }
