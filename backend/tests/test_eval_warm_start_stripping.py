"""CPU tests: warm-started distillation snapshots strip training keys for eval/export/resume.

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, Checkpoint, Evaluation, ExperimentRun
from test_distillation import _start
from test_evaluation_api import _wait_status
from test_evaluation_protocol import _protocol_body, _write_fake_protocol_worker
from test_warm_start_fold import _body, _seed_fold

TRAINING_ONLY_KEYS = {
    "distill_coef",
    "bc_coef",
    "expert_weights",
    "sample_balancing",
    "distill_optimizer",
    "warm_start",
}
NETWORK_KEYS = {
    "learning_rate",
    "num_steps_per_env",
    "clip_param",
    "actor_hidden_dims",
    "critic_hidden_dims",
    "activation",
    "obs_normalization",
}


def _assert_inference_algorithm(algorithm: dict[str, Any]) -> None:
    assert algorithm["algorithm"] == "rsl_rl_ppo"
    hparams = algorithm["hyperparameters"]
    assert "warm_start" not in hparams
    assert not (TRAINING_ONLY_KEYS & set(hparams))
    assert set(hparams) <= NETWORK_KEYS
    assert hparams["actor_hidden_dims"] == [32, 32]
    assert hparams["critic_hidden_dims"] == [32, 32]
    assert hparams["activation"] == "elu"


def _seed_warm_started_checkpoint(client, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]),
    )
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    assert run["spec_snapshot"]["algorithm"]["hyperparameters"]["warm_start"] == "teacher_fold"
    assert run["spec_snapshot"]["warm_start_teacher"]["policy_artifact_id"] == ids["walk_teacher_id"]

    weights = b"warm-started-distillation-student"
    store = client.app.state.artifact_store
    run_id = run["id"]
    experiment_id = ids["experiment_id"]
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).update(run_id, status="completed")
        relative = (
            f"{ids['project_id']}/experiments/{experiment_id}/runs/{run_id}/"
            "checkpoints/model_7.pt"
        )
        stored = store.write_bytes_atomic(relative, weights)
        artifact = Repository(session, Artifact).add(
            Artifact(
                kind="checkpoint_pt",
                relative_path=relative,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
                owner_type="run",
                owner_id=run_id,
            )
        )
        checkpoint = Repository(session, Checkpoint).add(
            Checkpoint(
                run_id=run_id,
                iteration=7,
                artifact_id=artifact.id,
                verified_finite=True,
            )
        )
        stored_run = Repository(session, ExperimentRun).get(run_id)
        assert stored_run is not None
        snapshot = json.loads(json.dumps(stored_run.spec_snapshot))
    ids.update(
        {
            "run_id": run_id,
            "checkpoint_id": checkpoint.id,
            "snapshot_before": snapshot,
        }
    )
    return ids


def _capture_specs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    from orbit_backend.evaluation import service as service_mod

    captured: list[dict[str, Any]] = []

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return ["true"]

    monkeypatch.setattr(service_mod.EvaluationService, "_build_engine_argv", _argv)
    return captured


def _run_snapshot(client, run_id: str) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    with session_scope(client.app.state.session_factory) as session:
        row = Repository(session, ExperimentRun).get(run_id)
        assert row is not None
        return json.loads(json.dumps(row.spec_snapshot))


def _warm_teacher_hash(client, ids: dict[str, Any]) -> str:  # type: ignore[no-untyped-def]
    warm = ids["snapshot_before"]["warm_start_teacher"]
    return hashlib.sha256(Path(warm["checkpoint_path"]).read_bytes()).hexdigest()


def test_checkpoint_evaluation_strips_training_keys_and_keeps_snapshot(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_warm_started_checkpoint(client, monkeypatch)
    jobs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        client.app.state.evaluation_orchestrator,
        "start_job",
        lambda **kwargs: jobs.append(kwargs),
    )
    captured = _capture_specs(monkeypatch)
    teacher_hash = _warm_teacher_hash(client, ids)

    resp = client.post(
        f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
        json={"num_episodes": 1, "seed": 3, "max_steps": 8, "prefer_gpu": False, "record_video": False},
    )
    assert resp.status_code == 201, resp.text
    assert len(captured) == 1
    _assert_inference_algorithm(captured[0]["algorithm"])
    assert _run_snapshot(client, ids["run_id"]) == ids["snapshot_before"]
    assert _warm_teacher_hash(client, ids) == teacher_hash


def test_export_strips_training_keys_and_keeps_snapshot(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_warm_started_checkpoint(client, monkeypatch)
    jobs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        client.app.state.evaluation_orchestrator,
        "start_job",
        lambda **kwargs: jobs.append(kwargs),
    )
    captured = _capture_specs(monkeypatch)
    teacher_hash = _warm_teacher_hash(client, ids)

    resp = client.post(
        f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
        json={"prefer_gpu": False},
    )
    assert resp.status_code == 201, resp.text
    assert len(captured) == 1
    _assert_inference_algorithm(captured[0]["algorithm"])
    assert _run_snapshot(client, ids["run_id"]) == ids["snapshot_before"]
    assert _warm_teacher_hash(client, ids) == teacher_hash


def test_protocol_evaluation_forensics_and_playback_strip_training_keys(
    client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_warm_started_checkpoint(client, monkeypatch)
    protocol_resp = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    )
    assert protocol_resp.status_code == 201, protocol_resp.text
    protocol = protocol_resp.json()
    script = _write_fake_protocol_worker(tmp_path)
    captured: list[dict[str, Any]] = []

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    monkeypatch.setattr(service_mod.EvaluationService, "_build_engine_argv", _argv)
    teacher_hash = _warm_teacher_hash(client, ids)

    resp = client.post(
        f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
        json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
    )
    assert resp.status_code == 201, resp.text
    detail = _wait_status(
        lambda: client.get(f"/api/v1/evaluations/{resp.json()['id']}").json(),
        want="completed",
    )
    assert len(captured) == 1
    _assert_inference_algorithm(captured[0]["algorithm"])
    assert detail["forensics_url"]
    forensics = client.get(detail["forensics_url"]).json()
    _assert_inference_algorithm(forensics["algorithm_snapshot"])
    playback = client.get(f"/api/v1/evaluations/{resp.json()['id']}/trajectory")
    assert playback.status_code == 200, playback.text
    assert playback.json()["num_frames"] == 4
    assert _run_snapshot(client, ids["run_id"]) == ids["snapshot_before"]
    assert _warm_teacher_hash(client, ids) == teacher_hash


def test_protocol_resume_strips_training_keys_and_keeps_snapshot(
    client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_warm_started_checkpoint(client, monkeypatch)
    protocol_resp = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    )
    assert protocol_resp.status_code == 201, protocol_resp.text
    protocol = protocol_resp.json()
    with session_scope(client.app.state.session_factory) as session:
        previous = Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=ids["checkpoint_id"],
                protocol_id=protocol["id"],
                num_episodes=protocol["num_episodes"],
                seed=protocol["seeds"][0],
                status="failed",
                summary_metrics={"resumable": True, "error": "interrupted"},
            )
        )
    captured: list[dict[str, Any]] = []
    script = _write_fake_protocol_worker(tmp_path, name="fake_resume_eval.py")

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    monkeypatch.setattr(service_mod.EvaluationService, "_build_engine_argv", _argv)

    resp = client.post(
        f"/api/v1/evaluations/{previous.id}/resume",
        json={"prefer_gpu": False},
    )
    assert resp.status_code == 201, resp.text
    detail = _wait_status(
        lambda: client.get(f"/api/v1/evaluations/{resp.json()['id']}").json(),
        want="completed",
    )
    assert len(captured) == 1
    _assert_inference_algorithm(captured[0]["algorithm"])
    forensics = client.get(detail["forensics_url"]).json()
    _assert_inference_algorithm(forensics["algorithm_snapshot"])
    assert _run_snapshot(client, ids["run_id"]) == ids["snapshot_before"]
