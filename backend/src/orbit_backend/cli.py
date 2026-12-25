"""Stateless ``orw`` CLI thin client over FastAPI REST API (ADR-006)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from orbit_backend.agent_client import OrbitApiClient, OrbitApiError


def _load_json_arg(raw: str) -> Any:
    if raw.startswith("@"):
        return json.loads(Path(raw[1:]).read_text(encoding="utf-8"))
    return json.loads(raw)


def _load_deployment_adapter_arg(raw: str) -> Any:
    """Parse --deployment-adapter: JSON object (or @file), else treat as a name."""
    if raw.startswith("@"):
        try:
            return _load_json_arg(raw)
        except (OSError, ValueError, RecursionError):
            return raw
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        return raw
    if isinstance(parsed, (dict, str)):
        return parsed
    return raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orw",
        description="ORBIT Robot Training Workbench CLI (stateless REST thin client).",
    )
    parser.add_argument("--base-url", default=None, help="ORBIT API base URL (default: ORBIT_API_URL or http://127.0.0.1:8000)")
    parser.add_argument("--token", default=None, help="Bearer token (default: ORW_ACCESS_TOKEN)")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. import_model
    p = sub.add_parser("import-model", aliases=["import_model"])
    p.add_argument("--project-id", required=True)
    p.add_argument("--file", required=True)
    p.add_argument("--name", default=None)

    # 2. inspect_model
    p = sub.add_parser("inspect-model", aliases=["inspect_model"])
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision-id", required=True)

    # 3. validate_model
    p = sub.add_parser("validate-model", aliases=["validate_model"])
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision-id", required=True)
    p.add_argument("--backend-id", default="mujoco_cpu")

    # 4. update_model_parameters
    p = sub.add_parser("update-model-parameters", aliases=["update_model_parameters"])
    p.add_argument("--model-id", required=True)
    p.add_argument("--parent-revision-id", required=True)
    p.add_argument("--overrides-json", required=True, help="JSON list or @file.json of ParameterOverride entries")
    p.add_argument("--dry-run", action="store_true")

    # 5. compare_model_versions
    p = sub.add_parser("compare-model-versions", aliases=["compare_model_versions"])
    p.add_argument("--model-id", required=True)
    p.add_argument("--from-revision-id", required=True)
    p.add_argument("--to-revision-id", required=True)

    # 6. create_task
    p = sub.add_parser("create-task", aliases=["create_task"])
    p.add_argument("--project-id", required=True)
    p.add_argument("--spec-json", required=True, help="JSON object or @file.json for task spec")
    p.add_argument("--dry-run", action="store_true")

    # 7. validate_task
    p = sub.add_parser("validate-task", aliases=["validate_task"])
    p.add_argument("--task-id", required=True)
    p.add_argument("--revision-id", required=True)
    p.add_argument("--model-revision-id", required=True)

    # 8. run_smoke_test
    p = sub.add_parser("run-smoke-test", aliases=["run_smoke_test"])
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--teachers", default=None, help="JSON list of {expert_id, policy_artifact_id}")
    p.add_argument("--expert-rule-config", default=None, help="JSON expert rule object")
    p.add_argument("--warm-start-checkpoint-id", default=None)
    p.add_argument("--resume-checkpoint-id", default=None)

    # 9. list_algorithm_profiles
    sub.add_parser("list-algorithm-profiles", aliases=["list_algorithm_profiles"])

    p = sub.add_parser("get-algorithm-profile", aliases=["get_algorithm_profile"])
    p.add_argument("--profile-id", required=True)

    p = sub.add_parser("create-algorithm-profile", aliases=["create_algorithm_profile"])
    p.add_argument(
        "--payload-json",
        required=True,
        help="JSON object or @file.json: {id?, algorithm, hyperparameters, parent_profile_id?, dry_run?}",
    )

    # 9. create_experiment
    p = sub.add_parser("create-experiment", aliases=["create_experiment"])
    p.add_argument("--project-id", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--model-revision-id", required=True)
    p.add_argument("--task-revision-id", required=True)
    p.add_argument("--backend-id", default="mjlab_warp")
    p.add_argument("--algorithm-profile-id", default="ppo_default")
    p.add_argument("--algorithm", default=None)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--max-iterations", type=int, default=1000)
    p.add_argument("--save-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)

    # 10. start_training
    p = sub.add_parser("start-training", aliases=["start_training"])
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--resume-checkpoint-id", default=None)
    p.add_argument("--warm-start-checkpoint-id", default=None)
    p.add_argument("--parent-run-id", default=None)
    p.add_argument("--approve", action="store_true")
    p.add_argument("--teachers", default=None, help="JSON list of {expert_id, policy_artifact_id}")
    p.add_argument("--expert-rule-config", default=None, help="JSON expert rule object")

    # 11. pause_training
    p = sub.add_parser("pause-training", aliases=["pause_training"])
    p.add_argument("--run-id", required=True)

    # 12. resume_training
    p = sub.add_parser("resume-training", aliases=["resume_training"])
    p.add_argument("--run-id", required=True)
    p.add_argument("--checkpoint-id", default=None)

    # 13. stop_training
    p = sub.add_parser("stop-training", aliases=["stop_training"])
    p.add_argument("--run-id", required=True)

    # 14. get_training_metrics
    p = sub.add_parser("get-training-metrics", aliases=["get_training_metrics"])
    p.add_argument("--run-id", required=True)

    # 15. compare_experiments
    p = sub.add_parser("compare-experiments", aliases=["compare_experiments"])
    p.add_argument("--run-id", dest="run_ids", action="append", required=True)

    # 16. evaluate_checkpoint
    p = sub.add_parser("evaluate-checkpoint", aliases=["evaluate_checkpoint"])
    p.add_argument("--checkpoint-id", required=True)
    p.add_argument("--num-episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--cpu", action="store_true")

    # 17. export_policy
    p = sub.add_parser("export-policy", aliases=["export_policy"])
    p.add_argument("--checkpoint-id", required=True)
    p.add_argument("--prefer-gpu", action="store_true")
    p.add_argument(
        "--deployment-adapter",
        default=None,
        help=(
            "Optional deployment adapter name or JSON object "
            '{"name": ..., "config": {...}} (or @file.json); named subprocess '
            "adapters are configured server-side"
        ),
    )

    p = sub.add_parser("get-export", aliases=["get_export"])
    p.add_argument("--export-id", required=True)

    p = sub.add_parser("create-evaluation-protocol", aliases=["create_evaluation_protocol"])
    p.add_argument("--project-id", required=True)
    p.add_argument("--payload-json", required=True, help="JSON object or @file.json")

    p = sub.add_parser("get-evaluation-protocol", aliases=["get_evaluation_protocol"])
    p.add_argument("--protocol-id", required=True)

    p = sub.add_parser("evaluate-protocol", aliases=["evaluate_protocol"])
    p.add_argument("--protocol-id", required=True)
    p.add_argument("--checkpoint-id", default=None)
    p.add_argument("--policy-artifact-id", default=None)
    p.add_argument("--cpu", action="store_true")

    p = sub.add_parser("get-evaluation", aliases=["get_evaluation"])
    p.add_argument("--evaluation-id", required=True)

    p = sub.add_parser("resume-evaluation", aliases=["resume_evaluation"])
    p.add_argument("--evaluation-id", required=True)
    p.add_argument("--cpu", action="store_true")

    p = sub.add_parser("compare-protocol-regression", aliases=["compare_protocol_regression"])
    p.add_argument("--protocol-id", required=True)
    p.add_argument("--left-evaluation-id", required=True)
    p.add_argument("--right-evaluation-id", required=True)

    p = sub.add_parser("import-teacher", aliases=["import_teacher"])
    p.add_argument("--project-id", required=True)
    p.add_argument("--payload-json", required=True, help="JSON object or @file.json")
    p.add_argument("--file", default=None, help="External checkpoint path")
    p.add_argument("--confirm-external", action="store_true")

    p = sub.add_parser("list-teachers", aliases=["list_teachers"])
    p.add_argument("--project-id", required=True)

    p = sub.add_parser("get-teacher", aliases=["get_teacher"])
    p.add_argument("--teacher-id", required=True)

    p = sub.add_parser("freeze-teacher", aliases=["freeze_teacher"])
    p.add_argument("--teacher-id", required=True)

    p = sub.add_parser("map-teacher-student", aliases=["map_teacher_student"])
    p.add_argument("--project-id", required=True)
    p.add_argument("--teacher-artifact-id", required=True)
    p.add_argument("--student-observation-json", required=True)
    p.add_argument("--student-action-json", required=True)

    p = sub.add_parser("record-student-initialization", aliases=["record_student_initialization"])
    p.add_argument("--project-id", required=True)
    p.add_argument("--student-experiment-id", required=True)
    p.add_argument("--policy-artifact-id", required=True)

    # Human approval & audit commands
    approvals = sub.add_parser("approvals")
    ap_sub = approvals.add_subparsers(dest="approvals_action", required=True)
    ap_list = ap_sub.add_parser("list")
    ap_list.add_argument("--status", default=None)
    ap_list.add_argument("--project-id", default=None)
    ap_approve = ap_sub.add_parser("approve")
    ap_approve.add_argument("run_id")
    ap_approve.add_argument("--token", dest="approval_token", default=None)
    ap_approve.add_argument("--comment", default="")
    ap_reject = ap_sub.add_parser("reject")
    ap_reject.add_argument("run_id")
    ap_reject.add_argument("--reason", default="")

    audit = sub.add_parser("audit")
    au_sub = audit.add_subparsers(dest="audit_action", required=True)
    au_list = au_sub.add_parser("list")
    au_list.add_argument("--actor", default=None)
    au_list.add_argument("--tool", default=None)
    au_list.add_argument("--limit", type=int, default=100)

    return parser


def dispatch(args: argparse.Namespace, client: OrbitApiClient) -> Any:
    cmd = str(args.command).replace("_", "-")
    if cmd == "import-model":
        return client.import_model(project_id=args.project_id, file_path=args.file, name=args.name)
    if cmd == "inspect-model":
        return client.inspect_model(model_id=args.model_id, revision_id=args.revision_id)
    if cmd == "validate-model":
        return client.validate_model(
            model_id=args.model_id,
            revision_id=args.revision_id,
            backend_id=args.backend_id,
        )
    if cmd == "update-model-parameters":
        overrides = _load_json_arg(args.overrides_json)
        return client.update_model_parameters(
            model_id=args.model_id,
            parent_revision_id=args.parent_revision_id,
            overrides=overrides,
            dry_run=bool(args.dry_run),
        )
    if cmd == "compare-model-versions":
        return client.compare_model_versions(
            model_id=args.model_id,
            from_revision_id=args.from_revision_id,
            to_revision_id=args.to_revision_id,
        )
    if cmd == "create-task":
        spec = dict(_load_json_arg(args.spec_json))
        if args.dry_run:
            spec["dry_run"] = True
        return client.create_task(project_id=args.project_id, **spec)
    if cmd == "validate-task":
        return client.validate_task(
            task_id=args.task_id,
            revision_id=args.revision_id,
            model_revision_id=args.model_revision_id,
        )
    if cmd == "run-smoke-test":
        return client.run_smoke_test(
            experiment_id=args.experiment_id,
            teachers=_load_json_arg(args.teachers) if args.teachers else None,
            expert_rule_config=_load_json_arg(args.expert_rule_config) if args.expert_rule_config else None,
            warm_start_checkpoint_id=args.warm_start_checkpoint_id,
            resume_checkpoint_id=args.resume_checkpoint_id,
        )
    if cmd == "list-algorithm-profiles":
        return client.list_algorithm_profiles()
    if cmd == "get-algorithm-profile":
        return client.get_algorithm_profile(profile_id=args.profile_id)
    if cmd == "create-algorithm-profile":
        payload = dict(_load_json_arg(args.payload_json))
        return client.create_algorithm_profile(
            algorithm=str(payload.get("algorithm") or ""),
            hyperparameters=dict(payload.get("hyperparameters") or {}),
            profile_id=payload.get("id"),
            parent_profile_id=payload.get("parent_profile_id"),
            dry_run=bool(payload.get("dry_run", False)),
        )
    if cmd == "create-experiment":
        return client.create_experiment(
            project_id=args.project_id,
            name=args.name,
            model_revision_id=args.model_revision_id,
            task_revision_id=args.task_revision_id,
            backend_id=args.backend_id,
            algorithm_profile_id=args.algorithm_profile_id,
            algorithm=args.algorithm,
            num_envs=args.num_envs,
            max_iterations=args.max_iterations,
            save_interval=args.save_interval,
            seed=args.seed,
        )
    if cmd == "start-training":
        return client.start_training(
            experiment_id=args.experiment_id,
            resume_checkpoint_id=args.resume_checkpoint_id,
            warm_start_checkpoint_id=args.warm_start_checkpoint_id,
            parent_run_id=args.parent_run_id,
            approve=bool(args.approve),
            teachers=_load_json_arg(args.teachers) if args.teachers else None,
            expert_rule_config=_load_json_arg(args.expert_rule_config) if args.expert_rule_config else None,
        )
    if cmd == "pause-training":
        return client.pause_training(run_id=args.run_id)
    if cmd == "resume-training":
        return client.resume_training(run_id=args.run_id, checkpoint_id=args.checkpoint_id)
    if cmd == "stop-training":
        return client.stop_training(run_id=args.run_id)
    if cmd == "get-training-metrics":
        return client.get_training_metrics(run_id=args.run_id)
    if cmd == "compare-experiments":
        return client.compare_experiments(run_ids=list(args.run_ids))
    if cmd == "evaluate-checkpoint":
        return client.evaluate_checkpoint(
            checkpoint_id=args.checkpoint_id,
            num_episodes=args.num_episodes,
            seed=args.seed,
            max_steps=args.max_steps,
            prefer_gpu=not bool(args.cpu),
        )
    if cmd == "export-policy":
        deployment_adapter = (
            _load_deployment_adapter_arg(args.deployment_adapter)
            if args.deployment_adapter is not None
            else None
        )
        return client.export_policy(
            checkpoint_id=args.checkpoint_id,
            prefer_gpu=bool(args.prefer_gpu),
            deployment_adapter=deployment_adapter,
        )
    if cmd == "get-export":
        return client.get_export(export_id=args.export_id)
    if cmd == "create-evaluation-protocol":
        return client.create_evaluation_protocol(
            project_id=args.project_id,
            payload=dict(_load_json_arg(args.payload_json)),
        )
    if cmd == "get-evaluation-protocol":
        return client.get_evaluation_protocol(protocol_id=args.protocol_id)
    if cmd == "evaluate-protocol":
        return client.evaluate_protocol(
            protocol_id=args.protocol_id,
            checkpoint_id=args.checkpoint_id,
            policy_artifact_id=args.policy_artifact_id,
            prefer_gpu=not bool(args.cpu),
        )
    if cmd == "get-evaluation":
        return client.get_evaluation(evaluation_id=args.evaluation_id)
    if cmd == "resume-evaluation":
        return client.resume_evaluation(
            evaluation_id=args.evaluation_id,
            prefer_gpu=not bool(args.cpu),
        )
    if cmd == "compare-protocol-regression":
        return client.compare_protocol_regression(
            protocol_id=args.protocol_id,
            left_evaluation_id=args.left_evaluation_id,
            right_evaluation_id=args.right_evaluation_id,
        )
    if cmd == "import-teacher":
        payload = dict(_load_json_arg(args.payload_json))
        if args.confirm_external:
            payload["confirm_external"] = True
        return client.import_teacher(
            project_id=args.project_id,
            payload=payload,
            file_path=args.file,
        )
    if cmd == "list-teachers":
        return client.list_teachers(project_id=args.project_id)
    if cmd == "get-teacher":
        return client.get_teacher(teacher_id=args.teacher_id)
    if cmd == "freeze-teacher":
        return client.freeze_teacher(teacher_id=args.teacher_id)
    if cmd == "map-teacher-student":
        return client.map_teacher_student(
            project_id=args.project_id,
            teacher_artifact_id=args.teacher_artifact_id,
            student_observation_contract=dict(_load_json_arg(args.student_observation_json)),
            student_action_contract=dict(_load_json_arg(args.student_action_json)),
        )
    if cmd == "record-student-initialization":
        return client.record_student_initialization(
            project_id=args.project_id,
            student_experiment_id=args.student_experiment_id,
            policy_artifact_id=args.policy_artifact_id,
        )
    if cmd == "approvals":
        if args.approvals_action == "list":
            return client.list_approvals(status=args.status, project_id=args.project_id)
        if args.approvals_action == "approve":
            return client.approve_run(
                run_id=args.run_id,
                approval_token=args.approval_token,
                comment=args.comment,
            )
        if args.approvals_action == "reject":
            return client.reject_run(run_id=args.run_id, reason=args.reason)
    if cmd == "audit" and args.audit_action == "list":
        return client.list_audit_logs(actor=args.actor, tool=args.tool, limit=args.limit)
    raise ValueError(f"unsupported command: {cmd}")


def run_cli(
    argv: Sequence[str],
    *,
    client: OrbitApiClient | None = None,
    stdout: Any | None = None,
    stderr: Any | None = None,
) -> int:
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(list(argv))

    owns_client = client is None
    api_client = (
        client
        if client is not None
        else OrbitApiClient(base_url=args.base_url, actor="cli", access_token=args.token)
    )
    try:
        result = dispatch(args, api_client)
        out.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        return 0
    except OrbitApiError as exc:
        err.write(json.dumps(exc.as_dict(), indent=2, ensure_ascii=False) + "\n")
        return 1
    finally:
        if owns_client:
            api_client.close()


def main(argv: Sequence[str] | None = None) -> None:
    code = run_cli(sys.argv[1:] if argv is None else argv)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
