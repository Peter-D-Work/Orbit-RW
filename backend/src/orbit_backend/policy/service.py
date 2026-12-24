"""Policy library service: name checkpoints, list, archive, compare."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from orbit_backend.db import schema
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    Artifact,
    Checkpoint,
    Evaluation,
    ExperimentRun,
    ExperimentSpec,
    Policy,
    Project,
    TaskRevision,
)
from orbit_backend.policy.errors import (
    CheckpointNotFound,
    PolicyConfigError,
    PolicyConflict,
    PolicyNotFound,
)

PolicyStatus = Literal["unevaluated", "evaluated", "sim_accepted", "exported"]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class PolicyService:
    def __init__(self, session: Session) -> None:
        self._session = session

    def create_policy(
        self,
        *,
        project_id: str,
        name: str,
        checkpoint_id: str,
        notes: str = "",
    ) -> dict[str, Any]:
        self._require_project(project_id)
        trimmed = name.strip()
        if not trimmed:
            raise PolicyConfigError("policy name is required")
        self._assert_name_available(project_id, trimmed)

        ctx = self._checkpoint_context(checkpoint_id)
        if ctx["project_id"] != project_id:
            raise PolicyConfigError("checkpoint does not belong to this project")

        policy = Policy(
            project_id=project_id,
            name=trimmed,
            checkpoint_id=checkpoint_id,
            experiment_spec_id=ctx["experiment_id"],
            model_revision_id=ctx["model_revision_id"],
            task_revision_id=ctx["task_revision_id"],
            notes=notes,
        )
        try:
            Repository(self._session, Policy).add(policy)
        except Exception as exc:
            raise PolicyConflict(f"could not create policy: {exc}") from exc
        return self.policy_row(policy)

    def list_policies(self, project_id: str, *, include_archived: bool = False) -> list[dict[str, Any]]:
        self._require_project(project_id)
        policies = Repository(self._session, Policy).find(project_id=project_id, limit=10_000)
        rows = [
            self.policy_row(policy)
            for policy in policies
            if include_archived or policy.archived_at is None
        ]
        rows.sort(key=lambda item: item["policy"].created_at, reverse=True)
        return rows

    def get_policy(self, policy_id: str) -> dict[str, Any]:
        policy = self._require_policy(policy_id)
        return self.policy_row(policy)

    def archive_policy(self, policy_id: str) -> dict[str, Any]:
        policy = self._require_policy(policy_id)
        if policy.archived_at is not None:
            return self.policy_row(policy)
        updated = Repository(self._session, Policy).update(
            policy_id,
            archived_at=_utcnow(),
            updated_at=_utcnow(),
        )
        # Archiving never deletes Checkpoint / Artifact files.
        return self.policy_row(updated)

    def compare_policies(self, policy_ids: list[str]) -> dict[str, Any]:
        if len(policy_ids) != 2:
            raise PolicyConfigError("compare requires exactly two policy ids")
        left = self.policy_row(self._require_policy(policy_ids[0]))
        right = self.policy_row(self._require_policy(policy_ids[1]))
        left_src = {
            "model_revision_id": left["model_revision_id"],
            "task_revision_id": left["task_revision_id"],
            "experiment_id": left["experiment_id"],
            "experiment_name": left["experiment_name"],
        }
        right_src = {
            "model_revision_id": right["model_revision_id"],
            "task_revision_id": right["task_revision_id"],
            "experiment_id": right["experiment_id"],
            "experiment_name": right["experiment_name"],
        }
        source_diff = {
            key: {"left": left_src[key], "right": right_src[key]}
            for key in left_src
            if left_src[key] != right_src[key]
        }
        left_metrics = left.get("evaluation_summary") or {}
        right_metrics = right.get("evaluation_summary") or {}
        metric_keys = sorted(set(left_metrics) | set(right_metrics))
        evaluation_diff = {
            key: {"left": left_metrics.get(key), "right": right_metrics.get(key)}
            for key in metric_keys
            if left_metrics.get(key) != right_metrics.get(key)
        }
        return {
            "left": left,
            "right": right,
            "source_diff": source_diff,
            "evaluation_diff": evaluation_diff,
        }

    def policy_row(self, policy: Policy) -> dict[str, Any]:
        ctx = self._checkpoint_context(policy.checkpoint_id)
        evaluations = Repository(self._session, Evaluation).find(
            checkpoint_id=policy.checkpoint_id, limit=10_000
        )
        evaluations.sort(key=lambda item: item.created_at, reverse=True)
        latest_eval = evaluations[0] if evaluations else None
        completed = [item for item in evaluations if item.status == "completed"]
        completed.sort(key=lambda item: item.created_at, reverse=True)
        best_eval = completed[0] if completed else latest_eval

        downloads = self._download_links(
            checkpoint_id=policy.checkpoint_id,
            checkpoint_artifact_id=ctx["checkpoint_artifact_id"],
            checkpoint_sha256=ctx["checkpoint_sha256"],
            evaluation=best_eval,
        )
        status = self._derive_status(evaluations=evaluations, downloads=downloads)
        deployment_files = self._deployment_files_for_checkpoint(ctx["checkpoint_sha256"])

        row: dict[str, Any] = {
            "policy": policy,
            "status": status,
            "experiment_id": ctx["experiment_id"],
            "experiment_name": ctx["experiment_name"],
            "model_revision_id": policy.model_revision_id,
            "task_revision_id": policy.task_revision_id,
            "task_id": ctx["task_id"],
            "checkpoint_id": policy.checkpoint_id,
            "resume_checkpoint_id": policy.checkpoint_id,
            "latest_evaluation_id": None if best_eval is None else best_eval.id,
            "evaluation_summary": None if best_eval is None else dict(best_eval.summary_metrics),
            "evaluation_status": None if best_eval is None else best_eval.status,
            "downloads": downloads,
            # Explicit allow-list — never emit hardware-verified wording.
            "status_labels": {
                "unevaluated": "unevaluated",
                "evaluated": "evaluated",
                "sim_accepted": "sim_accepted",
                "exported": "exported",
            },
        }
        if deployment_files:
            row["deployment_files"] = deployment_files
        return row

    def _deployment_files_for_checkpoint(
        self,
        checkpoint_sha256: str,
    ) -> list[dict[str, Any]]:
        """Deployment adapter artifacts persisted by the latest matching export."""
        arts = Repository(self._session, Artifact).find(limit=10_000)
        export_pts = [
            art
            for art in arts
            if art.owner_type == "export"
            and art.kind == "checkpoint_pt"
            and art.sha256 == checkpoint_sha256
        ]
        if not export_pts:
            return []
        export_pts.sort(key=lambda item: item.created_at, reverse=True)
        owner_id = export_pts[0].owner_id
        marker = f"/exports/{owner_id}/"
        rows: list[dict[str, Any]] = []
        for art in sorted(arts, key=lambda item: item.created_at):
            if (
                art.owner_type != "export"
                or art.owner_id != owner_id
                or art.kind != "deployment_file"
            ):
                continue
            rel = art.relative_path
            name = rel.split(marker, 1)[1] if marker in rel else rel.rsplit("/", 1)[-1]
            rows.append(
                {
                    "name": name,
                    "artifact_id": art.id,
                    "sha256": art.sha256,
                    "size_bytes": art.size_bytes,
                    "url": f"/api/v1/artifacts/{art.id}/content",
                }
            )
        return rows

    def _derive_status(
        self,
        *,
        evaluations: list[Evaluation],
        downloads: dict[str, str | None],
    ) -> PolicyStatus:
        status: PolicyStatus = "unevaluated"
        if evaluations:
            status = "evaluated"
        if any(item.status == "completed" for item in evaluations):
            status = "sim_accepted"
        if downloads.get("export_bundle") or downloads.get("policy_onnx"):
            status = "exported"
        return status

    def _download_links(
        self,
        *,
        checkpoint_id: str,
        checkpoint_artifact_id: str,
        checkpoint_sha256: str,
        evaluation: Evaluation | None,
    ) -> dict[str, str | None]:
        def href(artifact_id: str | None) -> str | None:
            if not artifact_id:
                return None
            return f"/api/v1/artifacts/{artifact_id}/content"

        onnx_id, bundle_id, export_pt_id = self._export_artifacts_for_checkpoint(
            checkpoint_id=checkpoint_id,
            checkpoint_sha256=checkpoint_sha256,
        )
        video_id = None if evaluation is None else evaluation.video_artifact_id
        return {
            "checkpoint_pt": href(checkpoint_artifact_id),
            "policy_onnx": href(onnx_id),
            "eval_video": href(video_id),
            "export_bundle": href(bundle_id),
            "export_pt": href(export_pt_id),
        }

    def _export_artifacts_for_checkpoint(
        self,
        *,
        checkpoint_id: str,
        checkpoint_sha256: str,
    ) -> tuple[str | None, str | None, str | None]:
        """Discover export artifacts linked to a checkpoint without new file servers.

        Export jobs persist artifacts with ``owner_type=export``. A matching
        ``checkpoint_pt`` copy shares the checkpoint sha256, which ties the
        export back to the source checkpoint.
        """
        del checkpoint_id  # reserved for future persisted export ownership
        arts = Repository(self._session, Artifact).find(limit=10_000)
        export_pts = [
            art
            for art in arts
            if art.owner_type == "export"
            and art.kind == "checkpoint_pt"
            and art.sha256 == checkpoint_sha256
        ]
        if not export_pts:
            return None, None, None
        export_pts.sort(key=lambda item: item.created_at, reverse=True)
        owner_id = export_pts[0].owner_id
        onnx_id = None
        bundle_id = None
        for art in arts:
            if art.owner_type != "export" or art.owner_id != owner_id:
                continue
            if art.kind == "policy_onnx":
                onnx_id = art.id
            elif art.kind == "export_bundle":
                bundle_id = art.id
        return onnx_id, bundle_id, export_pts[0].id

    def _checkpoint_context(self, checkpoint_id: str) -> dict[str, Any]:
        ckpt = Repository(self._session, Checkpoint).get(checkpoint_id)
        if ckpt is None:
            raise CheckpointNotFound(f"checkpoint not found: {checkpoint_id}")
        art = Repository(self._session, Artifact).get(ckpt.artifact_id)
        if art is None:
            raise CheckpointNotFound("checkpoint artifact missing")
        run = Repository(self._session, ExperimentRun).get(ckpt.run_id)
        if run is None:
            raise CheckpointNotFound("checkpoint run missing")
        spec = Repository(self._session, ExperimentSpec).get(run.experiment_spec_id)
        if spec is None:
            raise CheckpointNotFound("experiment spec missing")
        trev = Repository(self._session, TaskRevision).get(spec.task_revision_id)
        if trev is None:
            raise CheckpointNotFound("task revision missing")
        return {
            "project_id": spec.project_id,
            "experiment_id": spec.id,
            "experiment_name": spec.name,
            "model_revision_id": spec.model_revision_id,
            "task_revision_id": spec.task_revision_id,
            "task_id": trev.task_id,
            "checkpoint_artifact_id": art.id,
            "checkpoint_sha256": art.sha256,
        }

    def _require_project(self, project_id: str) -> Project:
        project = Repository(self._session, Project).get(project_id)
        if project is None:
            raise PolicyConfigError(f"project not found: {project_id}")
        return project

    def _require_policy(self, policy_id: str) -> Policy:
        policy = Repository(self._session, Policy).get(policy_id)
        if policy is None:
            raise PolicyNotFound(f"policy not found: {policy_id}")
        return policy

    def _assert_name_available(self, project_id: str, name: str) -> None:
        table = schema.policies
        row = self._session.execute(
            select(table.c.id).where(
                table.c.project_id == project_id,
                table.c.name == name,
                table.c.archived_at.is_(None),
            )
        ).first()
        if row is not None:
            raise PolicyConflict(f"policy name already in use: {name}")
