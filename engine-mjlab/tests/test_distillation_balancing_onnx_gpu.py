"""CUDA + ONNX: a student distilled with PET-153 settings exports through the normal export path.

Not part of required GitHub CI. Covers AC4: finite student checkpoint and ONNX consistency.
"""

from __future__ import annotations

import json
import os
import shutil
from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required")]

pytest.importorskip("mjlab")
pytest.importorskip("onnxruntime")

from test_distillation_rules_gpu import _setup_run  # noqa: E402


def test_balanced_decoupled_student_exports_to_onnx_within_tolerance(tmp_path: Path) -> None:
    from orbit_engine_mjlab import export_policy as export_entry
    from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter
    from orbit_engine_mjlab.translate import build_env_cfg

    smoke, task, teachers, rules, out, _, _, _ = _setup_run(tmp_path, with_transforms=False, warm=False)
    algorithm = deepcopy(smoke.algorithm)
    algorithm["hyperparameters"].update(
        {
            "expert_weights": {"walk_teacher": {"bc_weight": 1.0}, "recovery_teacher": {"bc_weight": 4.0, "distill_weight": 2.0}},
            "sample_balancing": {"mode": "balanced_oversample", "min_expert_samples_per_minibatch": 2,
                                 "max_oversample_ratio": 8.0},
            "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3, "lr_schedule": "cosine",
                                  "min_learning_rate": 1e-5, "weight_decay": 0.001, "max_grad_norm": 1.0,
                                  "updates_per_iteration": 4},
        }
    )
    result = DistillationAdapter().train(
        env_cfg=build_env_cfg(smoke), max_iterations=3, seed=0, output_dir=out, algorithm=algorithm,
        save_interval=1, device="cuda:0", load_mode="train", spec=smoke, teachers=teachers,
        expert_rule_config=rules, task_revision=task,
    )
    assert result["finite"] is True
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(metrics) == 3 and all("distill_lr" in row for row in metrics)
    payload = torch.load(Path(result["checkpoint_path"]), map_location="cpu", weights_only=False)
    assert payload["infos"]["orbit"]["role"] == "student"
    assert all(torch.isfinite(v).all() for v in payload["actor_state_dict"].values() if v.is_floating_point())

    export_out = smoke.workspace_root / "balanced_export"
    export_out.mkdir()
    checkpoint = export_out / "checkpoint.pt"
    shutil.copy2(result["checkpoint_path"], checkpoint)
    spec = {
        "workspace_root": str(smoke.workspace_root),
        "compiled_mjcf_path": str(smoke.compiled_mjcf_path),
        "task_revision": task,
        "policy_id": "student",
        "algorithm": algorithm,  # the full distillation profile, new keys included
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_id": "ckpt_balanced_student",
        "checkpoint_sha256": result["checkpoint_sha256"],
        "model_revision_id": "mrev_balanced_test",
        "export_id": "xprt_balanced_test",
        "output_dir": str(export_out.resolve()),
        "device": "cpu",
        "seed": 0,
        "num_envs": 1,
        "max_iterations": 1,
    }
    spec_path = export_out / "export_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    previous_gl = os.environ.get("MUJOCO_GL")
    os.environ["MUJOCO_GL"] = "disabled"
    try:
        assert export_entry.main(["--spec", str(spec_path), "--output-dir", str(export_out)]) == 0
    finally:
        if previous_gl is None:
            os.environ.pop("MUJOCO_GL", None)
        else:
            os.environ["MUJOCO_GL"] = previous_gl
    exported = json.loads((export_out / "result.json").read_text(encoding="utf-8"))
    assert exported["ok"] is True
    manifest = json.loads((export_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["observation_dim"] == 4  # student observation: joint_pos(2) + last_action(2), unchanged
    assert manifest["action_dim"] == 2
    assert float(manifest["consistency"]["max_abs_error"]) < 1e-5
    print("\nAC4 ONNX max_abs_error:", manifest["consistency"]["max_abs_error"])
    import onnxruntime as ort

    session = ort.InferenceSession(str(export_out / "policy.onnx"), providers=["CPUExecutionProvider"])
    assert int(session.get_inputs()[0].shape[-1]) == 4
