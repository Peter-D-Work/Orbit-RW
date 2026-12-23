"""GPU smoke entry: ``python -m orbit_engine_mjlab.smoke --spec SPEC --output-dir OUT``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any

from orbit_engine_mjlab.env_check import run_env_check
from orbit_engine_mjlab.smoke_spec import SpecRejected, ensure_within_root, load_smoke_spec

EXIT_OK = 0
EXIT_NON_FINITE = 2
EXIT_ENV_NOT_READY = 3
EXIT_SPEC_REJECTED = 4
EXIT_INTERNAL = 1

_MJLAB_IMPORT_TIMEOUT_S = 60.0


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _emit_result(payload: dict[str, Any], *, output_dir: Path | None) -> None:
    if output_dir is not None:
        _atomic_write_json(output_dir / "result.json", payload)
    # Contract: last stdout line is the result JSON object.
    print(json.dumps(payload, ensure_ascii=True), flush=True)


def _import_mjlab_with_timeout(timeout_s: float = _MJLAB_IMPORT_TIMEOUT_S) -> None:
    def _import() -> None:
        import mjlab  # noqa: F401

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_import)
        try:
            future.result(timeout=timeout_s)
        except FuturesTimeout as exc:
            raise TimeoutError(f"import mjlab exceeded {timeout_s}s") from exc


def _env_not_ready_reason(report: dict[str, Any]) -> str | None:
    if not report.get("overall_ok"):
        return "env_check.overall_ok is false"
    cuda = report.get("cuda") or {}
    if not cuda.get("available"):
        return "cuda.available is false"
    packages = report.get("packages") or {}
    mjlab_pkg = packages.get("mjlab") or {}
    if not mjlab_pkg.get("available"):
        return "packages.mjlab.available is false"
    graphics = report.get("graphics") or {}
    egl = graphics.get("egl") or {}
    if not egl.get("ok"):
        return "graphics.egl.ok is false"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ORBIT mjlab GPU smoke / PPO entry")
    parser.add_argument("--spec", required=True, help="Absolute path to smoke JSON spec")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Absolute output directory (must match spec.output_dir and lie in workspace_root)",
    )
    args = parser.parse_args(argv)

    output_dir_cli = Path(args.output_dir).expanduser()
    result_output: Path | None = None

    try:
        # Fail closed on MUJOCO_GL before any GPU work.
        os.environ["MUJOCO_GL"] = "egl"

        spec = load_smoke_spec(args.spec)
        output_dir = ensure_within_root(
            output_dir_cli.resolve() if output_dir_cli.is_absolute() else output_dir_cli,
            spec.workspace_root,
            field_name="output_dir",
        )
        if output_dir != spec.output_dir.resolve():
            raise SpecRejected(
                "PATH_ESCAPE",
                "CLI --output-dir must equal spec.output_dir",
                str(output_dir),
            )
        result_output = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        report = run_env_check()
        reason = _env_not_ready_reason(report)
        if reason is not None:
            payload = {
                "status": "failed",
                "checkpoint_path": None,
                "checkpoint_sha256": None,
                "finite": False,
                "iterations": 0,
                "metrics_path": str((output_dir / "metrics.jsonl").resolve()),
                "error": {
                    "code": "ENV_NOT_READY",
                    "message": reason,
                    "target": "env_check",
                },
            }
            _emit_result(payload, output_dir=output_dir)
            return EXIT_ENV_NOT_READY

        try:
            _import_mjlab_with_timeout()
        except TimeoutError as exc:
            payload = {
                "status": "failed",
                "checkpoint_path": None,
                "checkpoint_sha256": None,
                "finite": False,
                "iterations": 0,
                "metrics_path": str((output_dir / "metrics.jsonl").resolve()),
                "error": {
                    "code": "ENV_NOT_READY",
                    "message": str(exc),
                    "target": "mjlab",
                },
            }
            _emit_result(payload, output_dir=output_dir)
            return EXIT_ENV_NOT_READY

        from orbit_engine_mjlab.algorithms.registry import get_adapter_for_payload
        from orbit_engine_mjlab.ppo import NonFiniteError
        from orbit_engine_mjlab.translate import build_env_cfg

        env_cfg = build_env_cfg(spec)
        adapter = get_adapter_for_payload(spec.algorithm)
        train_kwargs: dict[str, Any] = {
            "env_cfg": env_cfg,
            "max_iterations": spec.max_iterations,
            "seed": spec.seed,
            "output_dir": output_dir,
            "resume_checkpoint": spec.resume_checkpoint,
            "algorithm": spec.algorithm,
            "save_interval": spec.save_interval,
            "device": "cuda:0",
            "load_mode": spec.load_mode,
            "warm_start_checkpoint": spec.warm_start_checkpoint,
        }
        if adapter.kind == "distillation":
            train_kwargs.update(
                spec=spec,
                teachers=(spec.raw or {}).get("teachers"),
                expert_rule_config=(spec.raw or {}).get("expert_rule_config"),
                task_revision=spec.task_revision,
            )
        try:
            train_result = adapter.train(**train_kwargs)
        except NonFiniteError as exc:
            manifest_path = output_dir / "run_manifest.json"
            engine_defaults = None
            if manifest_path.is_file():
                try:
                    engine_defaults = json.loads(manifest_path.read_text(encoding="utf-8")).get(
                        "engine_defaults"
                    )
                except (OSError, json.JSONDecodeError):
                    engine_defaults = None
            payload = {
                "status": "failed",
                "checkpoint_path": None,
                "checkpoint_sha256": None,
                "finite": False,
                "iterations": int(spec.max_iterations),
                "metrics_path": str((output_dir / "metrics.jsonl").resolve()),
                "run_manifest_path": str(manifest_path.resolve()) if manifest_path.is_file() else None,
                "engine_defaults": engine_defaults,
                "error": {"code": "NON_FINITE", "message": str(exc), "target": "checkpoint"},
            }
            _emit_result(payload, output_dir=output_dir)
            return EXIT_NON_FINITE

        payload = {
            "status": "completed",
            "checkpoint_path": train_result["checkpoint_path"],
            "checkpoint_sha256": train_result["checkpoint_sha256"],
            "finite": True,
            "iterations": int(train_result["iterations"]),
            "final_iteration": train_result.get("final_iteration"),
            "load_mode": train_result.get("load_mode"),
            "metrics_path": train_result["metrics_path"],
            "run_manifest_path": train_result["run_manifest_path"],
            "engine_defaults": train_result["engine_defaults"],
            "error": None,
        }
        _emit_result(payload, output_dir=output_dir)
        return EXIT_OK

    except SpecRejected as exc:
        payload = {
            "status": "failed",
            "checkpoint_path": None,
            "checkpoint_sha256": None,
            "finite": False,
            "iterations": 0,
            "metrics_path": None,
            "error": exc.as_error(),
        }
        _emit_result(payload, output_dir=result_output)
        return EXIT_SPEC_REJECTED
    except Exception as exc:  # noqa: BLE001
        payload = {
            "status": "failed",
            "checkpoint_path": None,
            "checkpoint_sha256": None,
            "finite": False,
            "iterations": 0,
            "metrics_path": None,
            "error": {
                "code": "INTERNAL",
                "message": f"{type(exc).__name__}: {exc}",
                "target": None,
            },
        }
        traceback.print_exc(file=sys.stderr)
        _emit_result(payload, output_dir=result_output)
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
