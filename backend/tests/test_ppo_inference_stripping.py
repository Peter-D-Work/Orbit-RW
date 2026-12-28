"""ORW-85: PPO training-only hyperparameters stay out of inference paths.

Covers backend inference_algorithm_profile, protocol evaluation spec/meta,
checkpoint target snapshot checks and forensics.json algorithm_snapshot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.evaluation.snapshots import resolve_checkpoint_target
from orbit_backend.training.algorithms import (
    PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS,
    inference_algorithm_profile,
)
from test_evaluation_api import _seed_checkpoint, _wait_status
from test_evaluation_protocol import _protocol_body, _write_fake_protocol_worker

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")

TRAINING_ONLY = {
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
}
INFERENCE_HPARAMS = {
    "learning_rate": 3e-4,
    "actor_hidden_dims": [128, 64],
    "activation": "relu",
}
FULL_PROFILE = {
    "id": "ppo_tuned_orw85",
    "algorithm": "rsl_rl_ppo",
    "hyperparameters": {**INFERENCE_HPARAMS, **TRAINING_ONLY},
}
STRIPPED_PROFILE = {
    "id": "ppo_tuned_orw85",
    "algorithm": "rsl_rl_ppo",
    "hyperparameters": dict(INFERENCE_HPARAMS),
}


def test_inference_algorithm_profile_strips_ppo_training_only_keys_and_preserves_input() -> None:
    source = json.loads(json.dumps(FULL_PROFILE))
    stripped = inference_algorithm_profile(source)
    assert stripped == STRIPPED_PROFILE
    assert source == FULL_PROFILE
    assert not (PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS & set(stripped["hyperparameters"]))


def test_protocol_evaluation_spec_meta_forensics_and_snapshot_strip_ppo_training_keys(
    client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(
        client,
        client.app.state.settings.workspace,
        algorithm=FULL_PROFILE,
    )
    protocol_resp = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    )
    assert protocol_resp.status_code == 201, protocol_resp.text
    protocol = protocol_resp.json()
    script = _write_fake_protocol_worker(tmp_path)
    captured_specs: list[dict[str, Any]] = []
    captured_meta: list[dict[str, Any]] = []

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured_specs.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    orchestrator = client.app.state.evaluation_orchestrator
    original_start_job = orchestrator.start_job

    def _start_job(**kwargs: Any) -> Any:
        captured_meta.append(dict(kwargs.get("meta") or {}))
        return original_start_job(**kwargs)

    monkeypatch.setattr(service_mod.EvaluationService, "_build_engine_argv", _argv)
    monkeypatch.setattr(orchestrator, "start_job", _start_job)

    with session_scope(client.app.state.session_factory) as session:
        target = resolve_checkpoint_target(session, ids["checkpoint_id"])
        assert target["algorithm"] == STRIPPED_PROFILE

    resp = client.post(
        f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
        json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
    )
    assert resp.status_code == 201, resp.text
    detail = _wait_status(
        lambda: client.get(f"/api/v1/evaluations/{resp.json()['id']}").json(),
        want="completed",
    )

    assert len(captured_specs) == 1
    assert captured_specs[0]["algorithm"] == STRIPPED_PROFILE
    assert len(captured_meta) == 1
    assert captured_meta[0]["algorithm"] == STRIPPED_PROFILE
    assert detail["forensics_url"]
    forensics = client.get(detail["forensics_url"]).json()
    assert forensics["algorithm_snapshot"] == STRIPPED_PROFILE
    assert not (
        PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS
        & set(forensics["algorithm_snapshot"]["hyperparameters"])
    )
