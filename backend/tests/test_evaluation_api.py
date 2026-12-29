"""HTTP tests for Evaluation Lab (fake eval/export workers, no GPU)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    Artifact,
    Checkpoint,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    RobotModel,
    TaskDefinition,
    TaskRevision,
)
from orbit_backend.evaluation.manifest import ONNX_MAX_ABS_ERROR_THRESHOLD, build_manifest

SHA = "e" * 64

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")


CUSTOM_PROFILE = {
    "id": "ppo_custom", "algorithm": "rsl_rl_ppo",
    "hyperparameters": {"actor_hidden_dims": [128, 64], "activation": "relu"},
}


def _seed_checkpoint(
    client,
    workspace: Path,
    *,
    algorithm: dict | None = None,
) -> dict[str, str]:  # type: ignore[no-untyped-def]
    project = client.post("/api/v1/projects", json={"name": "eval-proj"}).json()
    project_id = project["id"]
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store

    compiled_rel = f"{project_id}/models/m1/compiled.xml"
    abs_path = store.root / compiled_rel
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_text("<mujoco><worldbody><body name='base'><freejoint/></body></worldbody></mujoco>", encoding="utf-8")

    ckpt_rel = f"{project_id}/experiments/exp/runs/run/checkpoints/model_1.pt"
    ckpt_abs = store.root / ckpt_rel
    ckpt_abs.parent.mkdir(parents=True, exist_ok=True)
    ckpt_abs.write_bytes(b"fake-checkpoint-bytes")

    with session_scope(factory) as session:
        bundle = Repository(session, Artifact).add(
            Artifact(kind="mjcf_bundle", relative_path=f"{project_id}/robot.xml", size_bytes=1, sha256=SHA)
        )
        compiled = Repository(session, Artifact).add(
            Artifact(kind="compiled_mjcf", relative_path=compiled_rel, size_bytes=10, sha256=SHA)
        )
        ckpt_art = Repository(session, Artifact).add(
            Artifact(kind="checkpoint_pt", relative_path=ckpt_rel, size_bytes=20, sha256=SHA)
        )
        robot = Repository(session, RobotModel).add(
            RobotModel(project_id=project_id, name="bot", base_asset_bundle_id=bundle.id)
        )
        mrev = Repository(session, ModelRevision).add(
            ModelRevision(
                model_id=robot.id,
                revision_number=1,
                compiled_mjcf_artifact_id=compiled.id,
                content_sha256=SHA,
                created_by="gui",
            )
        )
        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name="walk")
        )
        trev = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                content_sha256=SHA,
                observations=[{"name": "jp", "component_type": "joint_pos", "params": {}}],
                actions=[{"name": "act", "component_type": "joint_position", "params": {}}],
                rewards=[{"name": "r", "component_type": "constant_reward", "params": {"value": 1.0}}],
                role_binding={
                    "base_body": "base",
                    "controlled_joints": [],
                    "actuators": ["m1"],
                    "contact_bodies": [],
                    "pose_sensors": [],
                    "target_sites": [],
                },
            )
        )
        spec = Repository(session, ExperimentSpec).add(
            ExperimentSpec(
                project_id=project_id,
                name="exp",
                model_revision_id=mrev.id,
                task_revision_id=trev.id,
                backend_id="mjlab_warp",
                algorithm_profile_id="ppo_default",
                num_envs=64,
                max_iterations=5,
                save_interval=5,
            )
        )
        run = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=spec.id,
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": project_id, "algorithm": algorithm or CUSTOM_PROFILE},
                dependency_versions={},
                created_by="gui",
            )
        )
        ckpt = Repository(session, Checkpoint).add(
            Checkpoint(
                run_id=run.id,
                iteration=1,
                artifact_id=ckpt_art.id,
                metrics_snapshot={"reward": 1.0},
                verified_finite=True,
            )
        )
        return {
            "project_id": project_id,
            "checkpoint_id": ckpt.id,
            "task_revision_id": trev.id,
            "model_revision_id": mrev.id,
        }


def test_eval_and_export_specs_strip_training_only_ppo_hyperparameters(client):  # type: ignore[no-untyped-def]
    from orbit_backend.training.algorithms import PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS

    training_keys = {key: 1 for key in PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS}
    training_keys.update(gamma=0.95, schedule="fixed", init_std=0.5, use_clipped_value_loss=False)
    full_profile = {
        "id": "ppo_tuned",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "actor_hidden_dims": [128, 64],
            "activation": "relu",
            **training_keys,
        },
    }
    ids = _seed_checkpoint(client, client.app.state.settings.workspace, algorithm=full_profile)
    captured: list[dict] = []
    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, "-c", "raise SystemExit(1)"]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        eval_resp = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={"num_episodes": 1, "seed": 3, "max_steps": 8, "prefer_gpu": False},
        )
        assert eval_resp.status_code == 201, eval_resp.text
        _wait_status(lambda: client.get(f"/api/v1/evaluations/{eval_resp.json()['id']}").json(), want="failed")
        export_resp = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={"prefer_gpu": False},
        )
        assert export_resp.status_code == 201, export_resp.text
        _wait_status(lambda: client.get(f"/api/v1/exports/{export_resp.json()['id']}").json(), want="failed")
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    assert len(captured) == 2
    for spec in captured:
        assert spec["algorithm"] == {
            "id": "ppo_tuned",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "learning_rate": 3e-4,
                "actor_hidden_dims": [128, 64],
                "activation": "relu",
            },
        }


def _fake_eval_worker(tmp_path: Path) -> Path:
    script = tmp_path / "fake_eval.py"
    script.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out / "trajectory.npz",
    joint_pos=np.zeros((8, 2), dtype=np.float32),
    joint_vel=np.zeros((8, 2), dtype=np.float32),
    imu=np.zeros((8, 3), dtype=np.float32),
    contact=np.zeros((8, 2), dtype=np.float32),
    reward_terms=np.ones((8, 1), dtype=np.float32),
    body_pos=np.zeros((8, 1, 3), dtype=np.float32),
    body_quat=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (8, 1, 1)),
    body_names=np.asarray(["base"]),
    dt=np.asarray([0.02], dtype=np.float32),
)
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text())
if spec["record_video"]:
    (out / "rollout.mp4").write_bytes(
        b"\\x00\\x00\\x00\\x18ftypmp42\\x00\\x00\\x00\\x00mp42isom\\x00\\x00\\x00\\x08free\\x00\\x00\\x00\\x08mdat"
    )
(out / "summary.json").write_text(json.dumps({
    "steps": 8, "episodes": 1, "mean_reward": 1.0, "terminated_episodes": 0
}), encoding="utf-8")
(out / "result.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
print(json.dumps({"ok": True}))
""",
        encoding="utf-8",
    )
    return script


def _fake_export_worker(tmp_path: Path, *, task_revision: dict) -> Path:
    script = tmp_path / "fake_export.py"
    manifest = build_manifest(
        checkpoint_id="ckpt_placeholder",
        checkpoint_sha256=SHA,
        model_revision_id="mrev_placeholder",
        task_revision=task_revision,
        observation_dim=2,
        action_dim=2,
        files={
            "policy.onnx": {
                "name": "policy.onnx",
                "sha256": hashlib.sha256(b"onnx").hexdigest(),
                "size_bytes": 4,
            },
            "policy.pt": {
                "name": "policy.pt",
                "sha256": hashlib.sha256(b"ptpt").hexdigest(),
                "size_bytes": 4,
            },
        },
        consistency={
            "max_abs_error": 1e-6,
            "threshold": ONNX_MAX_ABS_ERROR_THRESHOLD,
            "passed": True,
            "num_samples": 4,
        },
        export_id="xprt_placeholder",
    )
    # Embed as JSON literal for the worker script.
    payload = json.dumps(manifest)
    script.write_text(
        f"""
import json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text(encoding="utf-8"))
manifest = json.loads({payload!r})
manifest["export_id"] = spec["export_id"]
manifest["checkpoint_id"] = spec["checkpoint_id"]
manifest["model_revision_id"] = spec["model_revision_id"]
manifest["task_revision_id"] = spec["task_revision"]["id"]
manifest["task_revision"] = spec["task_revision"]
(out / "policy.onnx").write_bytes(b"onnx")
(out / "policy.pt").write_bytes(b"ptpt")
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")
(out / "result.json").write_text(json.dumps({{"ok": True, "max_abs_error": 1e-6}}), encoding="utf-8")
print(json.dumps({{"ok": True}}))
""",
        encoding="utf-8",
    )
    return script


def _wait_status(fetch, *, want: str, timeout_s: float = 8.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = fetch()
        status = last.get("status") or (last.get("evaluation") or {}).get("status")
        if status == want:
            return last
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {want}; last={last}")


@pytest.mark.parametrize("record_video", [True, False])
def test_evaluation_subprocess_produces_artifacts(client, tmp_path: Path, record_video: bool, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    script = _fake_eval_worker(tmp_path)

    from orbit_backend.evaluation import service as service_mod

    # CPU fallback records video only when OSMesa is available.
    monkeypatch.setattr(service_mod, "osmesa_available", lambda: True)

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        assert json.loads(spec_path.read_text())["algorithm"] == CUSTOM_PROFILE
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={"num_episodes": 1, "seed": 3, "max_steps": 8, "prefer_gpu": False,
                  **({} if record_video else {"record_video": False, "realtime": True})},
        )
        assert response.status_code == 201, response.text
        evl_id = response.json()["id"]
        detail = _wait_status(
            lambda: client.get(f"/api/v1/evaluations/{evl_id}").json(),
            want="completed",
        )
        evaluation = detail["evaluation"]
        assert evaluation["status"] == "completed"
        assert evaluation["trajectory_artifact_id"]
        assert bool(evaluation["video_artifact_id"]) == record_video
        assert detail["trajectory_url"]
        assert bool(detail["video_url"]) == record_video
        assert detail["live_frame"] is None

        traj = client.get(detail["trajectory_url"])
        assert traj.status_code == 200
        if record_video:
            video = client.get(detail["video_url"])
            assert video.status_code == 200
            assert video.headers["content-type"].startswith("video/")
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]


def test_evaluation_without_osmesa_completes_without_video_and_records_reason(
    client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    script = _fake_eval_worker(tmp_path)

    from orbit_backend.evaluation import service as service_mod

    monkeypatch.setattr(service_mod, "osmesa_available", lambda: False)
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    captured_specs: list[dict] = []

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured_specs.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={"num_episodes": 1, "seed": 3, "max_steps": 8, "prefer_gpu": False},
        )
        assert response.status_code == 201, response.text
        evl_id = response.json()["id"]
        detail = _wait_status(
            lambda: client.get(f"/api/v1/evaluations/{evl_id}").json(),
            want="completed",
        )
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    evaluation = detail["evaluation"]
    assert evaluation["status"] == "completed"
    assert evaluation["trajectory_artifact_id"]
    assert evaluation["video_artifact_id"] is None
    assert detail["video_url"] is None
    assert "OSMesa" in evaluation["summary_metrics"]["video_skipped_reason"]
    spec = captured_specs[0]
    assert spec["record_video"] is False
    assert spec["mujoco_gl"] == "disabled"
    assert "OSMesa" in spec["video_skipped_reason"]


@pytest.mark.parametrize(
    "osmesa_ok,record_video,expected_gl,expected_record_video",
    [
        (False, True, "disabled", False),
        (True, True, "osmesa", True),
        (False, False, "disabled", False),
        (True, False, "disabled", False),
    ],
)
def test_evaluation_subprocess_environment_drops_inherited_pyopengl_platform(
    client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    osmesa_ok: bool,
    record_video: bool,
    expected_gl: str,
    expected_record_video: bool,
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    captured = tmp_path / "captured.json"
    probe = tmp_path / "probe_eval_env.py"
    probe.write_text(
        f"""
import json, os, sys
from pathlib import Path
spec_path = Path(sys.argv[sys.argv.index("--spec") + 1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
Path({str(captured)!r}).write_text(
    json.dumps({{
        "env": {{
            "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
            "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
        }},
        "spec": spec,
    }}),
    encoding="utf-8",
)
sys.exit(1)
""",
        encoding="utf-8",
    )

    from orbit_backend.evaluation import service as service_mod

    monkeypatch.setattr(service_mod, "osmesa_available", lambda: osmesa_ok)
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        return [sys.executable, str(probe), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={
                "num_episodes": 1,
                "seed": 3,
                "max_steps": 8,
                "prefer_gpu": False,
                "record_video": record_video,
            },
        )
        assert response.status_code == 201, response.text
        evl_id = response.json()["id"]
        _wait_status(lambda: client.get(f"/api/v1/evaluations/{evl_id}").json(), want="failed")
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    data = json.loads(captured.read_text(encoding="utf-8"))
    assert data["env"]["MUJOCO_GL"] == expected_gl
    assert data["env"]["PYOPENGL_PLATFORM"] is None
    assert data["spec"]["mujoco_gl"] == expected_gl
    assert data["spec"]["record_video"] is expected_record_video
    if record_video and not osmesa_ok:
        assert "OSMesa" in data["spec"]["video_skipped_reason"]
    else:
        assert "video_skipped_reason" not in data["spec"]


def test_export_bundle_manifest_and_path_containment(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    task = {
        "id": ids["task_revision_id"],
        "task_id": "tsk_x",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": SHA,
        "observations": [{"name": "jp", "component_type": "joint_pos", "params": {}}],
        "actions": [{"name": "act", "component_type": "joint_position", "params": {}}],
        "rewards": [],
        "scene": {},
        "role_binding": {"base_body": "base"},
    }
    script = _fake_export_worker(tmp_path, task_revision=task)

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        assert json.loads(spec_path.read_text())["algorithm"] == CUSTOM_PROFILE
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={"prefer_gpu": False},
        )
        assert response.status_code == 201, response.text
        export_id = response.json()["id"]
        result = _wait_status(
            lambda: client.get(f"/api/v1/exports/{export_id}").json(),
            want="completed",
        )
        assert result["status"] == "completed"
        assert result["max_abs_error"] < ONNX_MAX_ABS_ERROR_THRESHOLD
        assert result["bundle_artifact_id"]
        assert result["onnx_artifact_id"]
        assert str(result["manifest_relative_path"]).startswith(f"{ids['project_id']}/exports/{export_id}/")
        assert ".." not in result["manifest_relative_path"]

        bundle = client.get(f"/api/v1/artifacts/{result['bundle_artifact_id']}/content")
        assert bundle.status_code == 200
        zpath = tmp_path / "bundle.zip"
        zpath.write_bytes(bundle.content)
        with zipfile.ZipFile(zpath) as archive:
            names = set(archive.namelist())
            assert names == {"policy.onnx", "policy.pt", "manifest.json"}
            manifest = json.loads(archive.read("manifest.json"))
            assert "balance_config" not in manifest["task_revision"]
            assert manifest["consistency"]["passed"] is True
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]


def test_list_project_checkpoints(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    response = client.get(f"/api/v1/projects/{ids['project_id']}/checkpoints")
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 1
    assert rows[0]["checkpoint"]["id"] == ids["checkpoint_id"]


def test_export_disables_mujoco_gl_and_passes_model_assets_dir(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    captured = tmp_path / "captured.json"
    probe = tmp_path / "probe_export.py"
    probe.write_text(
        f"""
import json, os, sys
from pathlib import Path
spec_path = Path(sys.argv[sys.argv.index("--spec") + 1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
Path({str(captured)!r}).write_text(
    json.dumps({{
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "model_assets_dir": spec.get("model_assets_dir"),
    }}),
    encoding="utf-8",
)
sys.exit(1)
""",
        encoding="utf-8",
    )

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        return [sys.executable, str(probe), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={"prefer_gpu": False},
        )
        assert response.status_code == 201, response.text
        export_id = response.json()["id"]
        _wait_status(
            lambda: client.get(f"/api/v1/exports/{export_id}").json(),
            want="failed",
        )
        assert captured.is_file()
        data = json.loads(captured.read_text(encoding="utf-8"))
        assert data["mujoco_gl"] == "disabled"
        assert data["model_assets_dir"] is not None
        assert Path(data["model_assets_dir"]).is_dir()
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]



def test_restart_recovers_running_evaluations(client):
    from orbit_backend.domain import Evaluation

    state = client.app.state
    ids = _seed_checkpoint(client, state.settings.workspace)
    with session_scope(state.session_factory) as session:
        ev = Repository(session, Evaluation).add(Evaluation(
            checkpoint_id=ids["checkpoint_id"], num_episodes=1, seed=0,
            status="running", summary_metrics={"reward": 1.5},
        ))
    assert state.evaluation_orchestrator.mark_interrupted_on_startup() == 1
    assert state.evaluation_orchestrator.mark_interrupted_on_startup() == 0
    with session_scope(state.session_factory) as session:
        row = Repository(session, Evaluation).get(ev.id)
        assert row.status == "failed"
        assert row.summary_metrics == {"reward": 1.5, "error": "interrupted by server restart"}


@pytest.mark.parametrize("busy", [False, True])
def test_gpu_export_owns_lock_or_uses_cpu(client, monkeypatch, busy):
    from orbit_backend.evaluation.service import EvaluationService
    from orbit_backend.evaluation import orchestrator

    state = client.app.state
    ids = _seed_checkpoint(client, state.settings.workspace)
    lock = state.training_orchestrator.gpu_lock
    if busy:
        assert lock.try_acquire("train", kind="train")

    def argv(self, *, module, spec_path, output_dir):
        spec = json.loads(spec_path.read_text())
        assert spec["algorithm"] == CUSTOM_PROFILE
        assert spec["device"] == ("cpu" if busy else "cuda:0")
        return [sys.executable, "-c", "raise SystemExit(1)"]

    start = orchestrator.ManagedProcess.start

    def checked_start(proc):
        assert lock.holder.kind == ("train" if busy else "export")
        return start(proc)

    monkeypatch.setattr(EvaluationService, "_build_engine_argv", argv)
    monkeypatch.setattr(orchestrator.ManagedProcess, "start", checked_start)
    response = client.post(f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports", json={"prefer_gpu": True})
    assert response.status_code == 201
    export_id = response.json()["id"]
    _wait_status(lambda: client.get(f"/api/v1/exports/{export_id}").json(), want="failed")
    if busy:
        assert lock.holder.run_id == "train"
        lock.release("train")
    assert lock.holder is None
