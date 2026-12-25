"""Stateless HTTP thin client for ORBIT REST API (ADR-006).

Used by both ``orw`` CLI and ``orw-mcp`` MCP Server. Never imports database,
ORM, or backend service modules directly — every operation goes through FastAPI.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import httpx

Actor = Literal["gui", "cli", "mcp"]


class OrbitApiError(Exception):
    """Structured error returned by the ORBIT FastAPI backend."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: list[Any] | None = None,
    ) -> None:
        super().__init__(f"{code} ({status_code}): {message}")
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or []

    def as_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            },
        }


class OrbitApiClient:
    """Thin REST client wrapping Agent-Native tools + approval/audit queries."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        actor: Actor = "cli",
        access_token: str | None = None,
        http_client: Any | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._actor: Actor = actor
        if actor == "mcp" and access_token is None:
            access_token = os.environ.get("ORW_MCP_TOKEN") or None
        self._access_token = access_token if access_token is not None else os.environ.get("ORW_ACCESS_TOKEN")
        resolved_base = (base_url or os.environ.get("ORBIT_API_URL") or "http://127.0.0.1:8000").rstrip("/")
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(base_url=resolved_base, timeout=timeout)
        )

    @property
    def actor(self) -> Actor:
        return self._actor

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OrbitApiClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {"X-Orbit-Actor": self._actor}
        if self._access_token:
            headers["Authorization"] = f"Bearer {self._access_token}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any | None = None,
        data: dict[str, Any] | None = None,
        files: Any | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {"headers": self._headers()}
        if params is not None:
            kwargs["params"] = params
        if json_body is not None:
            kwargs["json"] = json_body
        if data is not None:
            kwargs["data"] = data
        if files is not None:
            kwargs["files"] = files
        response = self._client.request(method, path, **kwargs)
        if response.status_code >= 400:
            code = "HTTP_ERROR"
            message = response.text or f"HTTP {response.status_code}"
            details: list[Any] = []
            try:
                payload = response.json()
                err = payload.get("error") if isinstance(payload, dict) else None
                if isinstance(err, dict):
                    code = str(err.get("code") or code)
                    message = str(err.get("message") or message)
                    details = list(err.get("details") or [])
            except Exception:
                pass
            raise OrbitApiError(
                status_code=response.status_code,
                code=code,
                message=message,
                details=details,
            )
        if not response.content:
            return {}
        return response.json()

    # ── Agent-Native Tools (docs/architecture/agent-api-design.md) ──

    def import_model(
        self,
        *,
        project_id: str,
        file_path: str,
        name: str | None = None,
    ) -> dict[str, Any]:
        path = Path(file_path)
        raw = path.read_bytes()
        form_data: dict[str, Any] = {"created_by": self._actor}
        if name is not None:
            form_data["name"] = name
        return self._request(
            "POST",
            f"/api/v1/projects/{project_id}/models",
            data=form_data,
            files={"file": (path.name, raw, "application/octet-stream")},
        )

    def inspect_model(self, *, model_id: str, revision_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/models/{model_id}/revisions/{revision_id}")

    def validate_model(
        self,
        *,
        model_id: str,
        revision_id: str,
        backend_id: str = "mujoco_cpu",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/models/{model_id}/revisions/{revision_id}/validate",
            json_body={"backend_id": backend_id},
        )

    def update_model_parameters(
        self,
        *,
        model_id: str,
        parent_revision_id: str,
        overrides: list[dict[str, Any]],
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/models/{model_id}/revisions",
            json_body={
                "parent_revision_id": parent_revision_id,
                "overrides": overrides,
                "dry_run": dry_run,
                "created_by": self._actor,
            },
        )

    def compare_model_versions(
        self,
        *,
        model_id: str,
        from_revision_id: str,
        to_revision_id: str,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/models/{model_id}/diff",
            params={"from": from_revision_id, "to": to_revision_id},
        )

    def create_task(
        self,
        *,
        project_id: str,
        name: str,
        control_dt: float = 0.02,
        decimation: int = 4,
        commands: list[dict[str, Any]] | None = None,
        observations: list[dict[str, Any]] | None = None,
        observation_contracts: list[dict[str, Any]] | None = None,
        observation_mappings: list[dict[str, Any]] | None = None,
        action_contracts: list[dict[str, Any]] | None = None,
        actions: list[dict[str, Any]] | None = None,
        rewards: list[dict[str, Any]] | None = None,
        terminations: list[dict[str, Any]] | None = None,
        events: list[dict[str, Any]] | None = None,
        randomization: list[dict[str, Any]] | None = None,
        curriculum: list[dict[str, Any]] | None = None,
        scene: dict[str, Any] | None = None,
        role_binding: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": name,
            "control_dt": control_dt,
            "decimation": decimation,
            "commands": commands or [],
            "observations": observations or [],
            "observation_contracts": observation_contracts or [],
            "observation_mappings": observation_mappings or [],
            "action_contracts": action_contracts or [],
            "actions": actions or [],
            "rewards": rewards or [],
            "terminations": terminations or [],
            "events": events or [],
            "randomization": randomization or [],
            "curriculum": curriculum or [],
            "dry_run": dry_run,
        }
        if scene is not None:
            body["scene"] = scene
        if role_binding is not None:
            body["role_binding"] = role_binding
        return self._request("POST", f"/api/v1/projects/{project_id}/tasks", json_body=body)

    def validate_task(
        self,
        *,
        task_id: str,
        revision_id: str,
        model_revision_id: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/tasks/{task_id}/revisions/{revision_id}/validate",
            json_body={"model_revision_id": model_revision_id},
        )

    def run_smoke_test(
        self,
        *,
        experiment_id: str,
        teachers: list[dict[str, Any]] | None = None,
        expert_rule_config: dict[str, Any] | None = None,
        warm_start_checkpoint_id: str | None = None,
        resume_checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"kind": "smoke", "created_by": self._actor}
        if teachers is not None:
            body["teachers"] = teachers
        if expert_rule_config is not None:
            body["expert_rule_config"] = expert_rule_config
        if warm_start_checkpoint_id is not None:
            body["warm_start_checkpoint_id"] = warm_start_checkpoint_id
        if resume_checkpoint_id is not None:
            body["resume_checkpoint_id"] = resume_checkpoint_id
        return self._request(
            "POST",
            f"/api/v1/experiments/{experiment_id}/runs",
            json_body=body,
        )

    def list_algorithm_profiles(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/algorithm-profiles")

    def get_algorithm_profile(self, *, profile_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/algorithm-profiles/{profile_id}")

    def create_algorithm_profile(
        self,
        *,
        algorithm: str,
        hyperparameters: dict[str, Any],
        profile_id: str | None = None,
        parent_profile_id: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "algorithm": algorithm,
            "hyperparameters": hyperparameters,
            "dry_run": dry_run,
        }
        if profile_id is not None:
            body["id"] = profile_id
        if parent_profile_id is not None:
            body["parent_profile_id"] = parent_profile_id
        return self._request("POST", "/api/v1/algorithm-profiles", json_body=body)

    def create_experiment(
        self,
        *,
        project_id: str,
        name: str,
        model_revision_id: str,
        task_revision_id: str,
        backend_id: str = "mjlab_warp",
        algorithm_profile_id: str = "ppo_default",
        algorithm: str | None = None,
        num_envs: int = 512,
        max_iterations: int = 1000,
        save_interval: int = 50,
        seed: int = 42,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/projects/{project_id}/experiments",
            json_body={
                "name": name,
                "model_revision_id": model_revision_id,
                "task_revision_id": task_revision_id,
                "backend_id": backend_id,
                "algorithm_profile_id": algorithm_profile_id,
                "algorithm": algorithm,
                "num_envs": num_envs,
                "max_iterations": max_iterations,
                "save_interval": save_interval,
                "seed": seed,
            },
        )

    def start_training(
        self,
        *,
        experiment_id: str,
        resume_checkpoint_id: str | None = None,
        warm_start_checkpoint_id: str | None = None,
        parent_run_id: str | None = None,
        approve: bool = False,
        teachers: list[dict[str, Any]] | None = None,
        expert_rule_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "kind": "train",
            "created_by": self._actor,
            "approve": approve,
        }
        if resume_checkpoint_id is not None:
            body["resume_checkpoint_id"] = resume_checkpoint_id
        if warm_start_checkpoint_id is not None:
            body["warm_start_checkpoint_id"] = warm_start_checkpoint_id
        if parent_run_id is not None:
            body["parent_run_id"] = parent_run_id
        if teachers is not None:
            body["teachers"] = teachers
        if expert_rule_config is not None:
            body["expert_rule_config"] = expert_rule_config
        return self._request("POST", f"/api/v1/experiments/{experiment_id}/runs", json_body=body)

    def pause_training(self, *, run_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/runs/{run_id}/pause")

    def resume_training(
        self,
        *,
        run_id: str,
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"created_by": self._actor}
        if checkpoint_id is not None:
            body["checkpoint_id"] = checkpoint_id
        return self._request("POST", f"/api/v1/runs/{run_id}/resume", json_body=body)

    def stop_training(self, *, run_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/runs/{run_id}/stop")

    def get_training_metrics(self, *, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/runs/{run_id}/metrics")

    def compare_experiments(self, *, run_ids: list[str]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/runs/compare", json_body={"run_ids": run_ids})

    def create_evaluation_protocol(
        self,
        *,
        project_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/projects/{project_id}/evaluation-protocols",
            json_body=payload,
        )

    def get_evaluation_protocol(self, *, protocol_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/evaluation-protocols/{protocol_id}")

    def evaluate_protocol(
        self,
        *,
        protocol_id: str,
        checkpoint_id: str | None = None,
        policy_artifact_id: str | None = None,
        prefer_gpu: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"prefer_gpu": prefer_gpu}
        if checkpoint_id is not None:
            body["checkpoint_id"] = checkpoint_id
        if policy_artifact_id is not None:
            body["policy_artifact_id"] = policy_artifact_id
        return self._request(
            "POST",
            f"/api/v1/evaluation-protocols/{protocol_id}/evaluations",
            json_body=body,
        )

    def get_evaluation(self, *, evaluation_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/evaluations/{evaluation_id}")

    def resume_evaluation(
        self,
        *,
        evaluation_id: str,
        prefer_gpu: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/evaluations/{evaluation_id}/resume",
            json_body={"prefer_gpu": prefer_gpu},
        )

    def compare_protocol_regression(
        self,
        *,
        protocol_id: str,
        left_evaluation_id: str,
        right_evaluation_id: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/evaluation-protocols/{protocol_id}/regressions",
            json_body={
                "left_evaluation_id": left_evaluation_id,
                "right_evaluation_id": right_evaluation_id,
            },
        )

    def evaluate_checkpoint(
        self,
        *,
        checkpoint_id: str,
        num_episodes: int = 1,
        seed: int = 42,
        max_steps: int = 250,
        prefer_gpu: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/checkpoints/{checkpoint_id}/evaluations",
            json_body={
                "num_episodes": num_episodes,
                "seed": seed,
                "max_steps": max_steps,
                "prefer_gpu": prefer_gpu,
            },
        )

    def export_policy(
        self,
        *,
        checkpoint_id: str,
        prefer_gpu: bool = False,
        deployment_adapter: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"prefer_gpu": prefer_gpu}
        if deployment_adapter is not None:
            payload["deployment_adapter"] = deployment_adapter
        return self._request(
            "POST",
            f"/api/v1/checkpoints/{checkpoint_id}/exports",
            json_body=payload,
        )

    def get_export(self, *, export_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/exports/{export_id}")

    def import_teacher(
        self,
        *,
        project_id: str,
        payload: dict[str, Any],
        file_path: str | None = None,
    ) -> dict[str, Any]:
        if file_path:
            path = Path(file_path)
            return self._request(
                "POST",
                f"/api/v1/projects/{project_id}/teachers/import",
                data={"payload": json.dumps(payload)},
                files={"file": (path.name, path.read_bytes(), "application/octet-stream")},
            )
        return self._request(
            "POST",
            f"/api/v1/projects/{project_id}/teachers/import",
            json_body=payload,
        )

    def list_teachers(self, *, project_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/api/v1/projects/{project_id}/teachers")

    def get_teacher(self, *, teacher_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/teachers/{teacher_id}")

    def freeze_teacher(self, *, teacher_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/teachers/{teacher_id}/freeze")

    def map_teacher_student(
        self,
        *,
        project_id: str,
        teacher_artifact_id: str,
        student_observation_contract: dict[str, Any],
        student_action_contract: dict[str, Any],
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/teachers/mappings",
            json_body={
                "project_id": project_id,
                "teacher_artifact_id": teacher_artifact_id,
                "student_observation_contract": student_observation_contract,
                "student_action_contract": student_action_contract,
            },
        )

    def record_student_initialization(
        self,
        *,
        project_id: str,
        student_experiment_id: str,
        policy_artifact_id: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/teachers/student-initializations",
            json_body={
                "project_id": project_id,
                "student_experiment_id": student_experiment_id,
                "policy_artifact_id": policy_artifact_id,
            },
        )

    # ── Human approval & audit endpoints (used by GUI / CLI, never MCP self-approval) ──

    def list_approvals(
        self,
        *,
        status: str | None = None,
        project_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if status is not None:
            params["status"] = status
        if project_id is not None:
            params["project_id"] = project_id
        return self._request("GET", "/api/v1/approvals", params=params)

    def approve_run(
        self,
        *,
        run_id: str,
        approval_token: str | None = None,
        comment: str = "",
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"actor": self._actor, "comment": comment}
        if approval_token is not None:
            body["approval_token"] = approval_token
        return self._request("POST", f"/api/v1/runs/{run_id}/approve", json_body=body)

    def reject_run(
        self,
        *,
        run_id: str,
        reason: str = "",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/runs/{run_id}/reject",
            json_body={"actor": self._actor, "reason": reason},
        )

    def list_audit_logs(
        self,
        *,
        actor: str | None = None,
        tool: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if actor is not None:
            params["actor"] = actor
        if tool is not None:
            params["tool"] = tool
        return self._request("GET", "/api/v1/audit-logs", params=params)
