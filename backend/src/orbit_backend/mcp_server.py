"""Stateless ``orw-mcp`` MCP Server over JSON-RPC 2.0 stdio (ADR-006).

Exposes ONLY the whitelisted ORBIT tools from docs/architecture/agent-api-design.md.
Never exposes arbitrary shell execution, direct filesystem writes, or self-approval.
All operations call the FastAPI REST API via ``OrbitApiClient(actor="mcp")``.
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from orbit_backend.agent_client import OrbitApiClient, OrbitApiError

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "orw-mcp", "version": "0.1.0"}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "import_model",
        "description": "[Write] Import an MJCF XML or ZIP asset bundle into a project and create revision 1.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "file_path": {"type": "string"},
                "name": {"type": "string"},
            },
            "required": ["project_id", "file_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_model",
        "description": "[Read] Inspect model tree structure, physical summary, overrides, and validation status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string"},
                "revision_id": {"type": "string"},
            },
            "required": ["model_id", "revision_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_model",
        "description": "[Read/Compute] Compile and diagnose a model revision against the selected backend.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string"},
                "revision_id": {"type": "string"},
                "backend_id": {"type": "string", "enum": ["mujoco_cpu", "mjlab_warp"], "default": "mujoco_cpu"},
            },
            "required": ["model_id", "revision_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_model_parameters",
        "description": "[Write (dry_run supported)] Apply structured parameter overrides and return structured Diff + new revision (or preview when dry_run=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string"},
                "parent_revision_id": {"type": "string"},
                "overrides": {"type": "array", "items": {"type": "object"}},
                "dry_run": {"type": "boolean", "default": False},
            },
            "required": ["model_id", "parent_revision_id", "overrides"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_model_versions",
        "description": "[Read] Compare two model revisions and return structured added/changed/removed parameter Diff.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string"},
                "from_revision_id": {"type": "string"},
                "to_revision_id": {"type": "string"},
            },
            "required": ["model_id", "from_revision_id", "to_revision_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_task",
        "description": "[Write (dry_run supported)] Create a structured TaskDefinition and TaskRevision (preview without saving when dry_run=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "name": {"type": "string"},
                "control_dt": {"type": "number", "default": 0.02},
                "decimation": {"type": "integer", "default": 4},
                "commands": {"type": "array", "items": {"type": "object"}},
                "observations": {"type": "array", "items": {"type": "object"}},
                "observation_contracts": {"type": "array", "items": {"type": "object"}},
                "observation_mappings": {"type": "array", "items": {"type": "object"}},
                "action_contracts": {"type": "array", "items": {"type": "object"}},
                "actions": {"type": "array", "items": {"type": "object"}},
                "rewards": {"type": "array", "items": {"type": "object"}},
                "terminations": {"type": "array", "items": {"type": "object"}},
                "events": {"type": "array", "items": {"type": "object"}},
                "randomization": {"type": "array", "items": {"type": "object"}},
                "curriculum": {"type": "array", "items": {"type": "object"}},
                "scene": {"type": "object"},
                "role_binding": {"type": "object"},
                "dry_run": {"type": "boolean", "default": False},
            },
            "required": ["project_id", "name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_task",
        "description": "[Read] Validate task dimensions, component types, units, and joint/sensor references against a model revision.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "revision_id": {"type": "string"},
                "model_revision_id": {"type": "string"},
            },
            "required": ["task_id", "revision_id", "model_revision_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_smoke_test",
        "description": "[Compute (Low)] Launch a fixed small-scale smoke run (64 envs / 5 iterations) for an experiment.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string"},
                "teachers": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "properties": {
                            "expert_id": {"type": "string"},
                            "policy_artifact_id": {"type": "string"},
                        },
                        "required": ["expert_id", "policy_artifact_id"],
                        "additionalProperties": False,
                    },
                },
                "expert_rule_config": {"type": "object"},
                "warm_start_checkpoint_id": {"type": "string"},
                "resume_checkpoint_id": {"type": "string"},
            },
            "required": ["experiment_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_algorithm_profiles",
        "description": "[Read] List seeded and user-created AlgorithmProfiles with the algorithm registry.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_algorithm_profile",
        "description": "[Read] Read one AlgorithmProfile including version, lineage and content hash.",
        "inputSchema": {
            "type": "object",
            "properties": {"profile_id": {"type": "string"}},
            "required": ["profile_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_algorithm_profile",
        "description": "[Write (dry_run supported)] Validate and create an immutable, content-hashed AlgorithmProfile; use parent_profile_id to create a new version.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "algorithm": {"type": "string"},
                "hyperparameters": {"type": "object"},
                "id": {"type": "string"},
                "parent_profile_id": {"type": "string"},
                "dry_run": {"type": "boolean", "default": False},
            },
            "required": ["algorithm", "hyperparameters"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_experiment",
        "description": "[Write] Create an ExperimentSpec binding ModelRevision, TaskRevision, Algorithm, and Backend.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "name": {"type": "string"},
                "model_revision_id": {"type": "string"},
                "task_revision_id": {"type": "string"},
                "backend_id": {"type": "string", "enum": ["mujoco_cpu", "mjlab_warp"], "default": "mjlab_warp"},
                "algorithm_profile_id": {"type": "string", "default": "ppo_default"},
                "algorithm": {"type": "string"},
                "num_envs": {"type": "integer", "default": 512},
                "max_iterations": {"type": "integer", "default": 1000},
                "save_interval": {"type": "integer", "default": 50},
                "seed": {"type": "integer", "default": 42},
            },
            "required": ["project_id", "name", "model_revision_id", "task_revision_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "start_training",
        "description": "[High-Cost (Approval Required)] Request formal training. High-cost runs enter pending_approval until a human approves via GUI or CLI.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string"},
                "resume_checkpoint_id": {"type": "string"},
                "warm_start_checkpoint_id": {"type": "string"},
                "parent_run_id": {"type": "string"},
                "teachers": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "properties": {
                            "expert_id": {"type": "string"},
                            "policy_artifact_id": {"type": "string"},
                        },
                        "required": ["expert_id", "policy_artifact_id"],
                        "additionalProperties": False,
                    },
                },
                "expert_rule_config": {"type": "object"},
            },
            "required": ["experiment_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "pause_training",
        "description": "[Write] Pause a running training job via process-group SIGSTOP.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "resume_training",
        "description": "[Write] Resume a paused run (SIGCONT) or launch a continuation run from a checkpoint for a stopped run.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "checkpoint_id": {"type": "string"},
            },
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "stop_training",
        "description": "[Write] Stop a running/paused training process group while preserving saved checkpoints.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_training_metrics",
        "description": "[Read] Fetch structured training curves, resource readings, log tail, and checkpoints for a run.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_experiments",
        "description": "[Read] Compare configuration diffs and metric curves across 2-8 training runs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 8},
            },
            "required": ["run_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "evaluate_checkpoint",
        "description": "[Compute] Launch standalone single-environment evaluation producing trajectory, metrics, and video.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "checkpoint_id": {"type": "string"},
                "num_episodes": {"type": "integer", "default": 1},
                "seed": {"type": "integer", "default": 42},
                "max_steps": {"type": "integer", "default": 250},
                "prefer_gpu": {"type": "boolean", "default": True},
            },
            "required": ["checkpoint_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_policy",
        "description": "[Compute] Export PT/ONNX + manifest bundle and run PT/ONNX numerical consistency verification, optionally invoking a server-configured named deployment export adapter (name + optional JSON config only) with preflight validation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "checkpoint_id": {"type": "string"},
                "prefer_gpu": {"type": "boolean", "default": False},
                "deployment_adapter": {
                    "oneOf": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "config": {"type": "object"},
                            },
                            "required": ["name"],
                            "additionalProperties": False,
                        },
                    ]
                },
            },
            "required": ["checkpoint_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_evaluation_protocol",
        "description": "[Write] Create an immutable Evaluation Protocol with seeds, scenes, metrics and regression thresholds.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "payload": {"type": "object"},
            },
            "required": ["project_id", "payload"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_evaluation_protocol",
        "description": "[Read] Read one Evaluation Protocol.",
        "inputSchema": {
            "type": "object",
            "properties": {"protocol_id": {"type": "string"}},
            "required": ["protocol_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "evaluate_protocol",
        "description": "[Compute] Evaluate a checkpoint or policy artifact against an Evaluation Protocol.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "protocol_id": {"type": "string"},
                "checkpoint_id": {"type": "string"},
                "policy_artifact_id": {"type": "string"},
                "prefer_gpu": {"type": "boolean", "default": True},
            },
            "required": ["protocol_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_evaluation",
        "description": "[Read] Read one evaluation, including protocol cells and forensics links.",
        "inputSchema": {
            "type": "object",
            "properties": {"evaluation_id": {"type": "string"}},
            "required": ["evaluation_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "resume_evaluation",
        "description": "[Compute] Resume an unfinished protocol evaluation, reusing completed (scene, seed) cells.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "evaluation_id": {"type": "string"},
                "prefer_gpu": {"type": "boolean", "default": True},
            },
            "required": ["evaluation_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_protocol_regression",
        "description": "[Read] Compare two protocol evaluations and mark metrics that exceed regression thresholds.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "protocol_id": {"type": "string"},
                "left_evaluation_id": {"type": "string"},
                "right_evaluation_id": {"type": "string"},
            },
            "required": ["protocol_id", "left_evaluation_id", "right_evaluation_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "import_teacher",
        "description": "[Write] Register a frozen teacher Policy Artifact. External files require user confirmation and cannot be confirmed by MCP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "payload": {"type": "object"},
                "file_path": {"type": "string"},
            },
            "required": ["project_id", "payload"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_teachers",
        "description": "[Read] List frozen teacher Policy Artifacts in a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "string"}},
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_teacher",
        "description": "[Read] Read one teacher Policy Artifact.",
        "inputSchema": {
            "type": "object",
            "properties": {"teacher_id": {"type": "string"}},
            "required": ["teacher_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "freeze_teacher",
        "description": "[Write] Mark a teacher Policy Artifact as frozen.",
        "inputSchema": {
            "type": "object",
            "properties": {"teacher_id": {"type": "string"}},
            "required": ["teacher_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "map_teacher_student",
        "description": "[Write] Record a teacher-student mapping. Action contract mismatch is rejected.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "teacher_artifact_id": {"type": "string"},
                "student_observation_contract": {"type": "object"},
                "student_action_contract": {"type": "object"},
            },
            "required": [
                "project_id",
                "teacher_artifact_id",
                "student_observation_contract",
                "student_action_contract",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "record_student_initialization",
        "description": "[Write] Record that a student experiment may warm-start from a Policy Artifact. Does not start distillation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "student_experiment_id": {"type": "string"},
                "policy_artifact_id": {"type": "string"},
            },
            "required": ["project_id", "student_experiment_id", "policy_artifact_id"],
            "additionalProperties": False,
        },
    },
]

TOOL_NAMES: frozenset[str] = frozenset(item["name"] for item in TOOL_DEFINITIONS)


class McpServer:
    """JSON-RPC 2.0 MCP server delegating exclusively to ``OrbitApiClient``."""

    def __init__(self, client: OrbitApiClient) -> None:
        self._client = client

    def list_tools(self) -> list[dict[str, Any]]:
        return list(TOOL_DEFINITIONS)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name not in TOOL_NAMES:
            raise KeyError(f"tool not allowed: {name}")
        if name == "start_training":
            # Never allow MCP agent to pass approve=True.
            args.pop("approve", None)
        if name == "import_teacher":
            payload = dict(args.get("payload") or {})
            payload.pop("confirm_external", None)
            args["payload"] = payload
        if name == "create_algorithm_profile" and "id" in args:
            args["profile_id"] = args.pop("id")
        method = getattr(self._client, name)
        return method(**args)

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return _jsonrpc_ok(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            )
        if method == "ping":
            return _jsonrpc_ok(req_id, {})
        if method == "tools/list":
            return _jsonrpc_ok(req_id, {"tools": self.list_tools()})
        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or tool_name not in TOOL_NAMES:
                return _jsonrpc_error(req_id, -32601, f"Unknown or disallowed tool: {tool_name}")
            if not isinstance(arguments, dict):
                return _jsonrpc_error(req_id, -32602, "Tool arguments must be an object")
            try:
                result = self.call_tool(tool_name, arguments)
            except OrbitApiError as exc:
                payload = exc.as_dict()
                return _jsonrpc_ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                        "structuredContent": payload,
                        "isError": True,
                    },
                )
            except TypeError as exc:
                return _jsonrpc_error(req_id, -32602, f"Invalid tool arguments: {exc}")
            return _jsonrpc_ok(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "structuredContent": result,
                    "isError": False,
                },
            )
        if req_id is None:
            return None
        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                reply = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
                out_stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue
            if not isinstance(message, dict):
                reply = _jsonrpc_error(None, -32600, "Invalid Request")
                out_stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue
            reply = self.handle_message(message)
            if reply is not None:
                out_stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
                out_stream.flush()


def _jsonrpc_ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def main() -> None:
    with OrbitApiClient(actor="mcp") as client:
        McpServer(client).serve_stdio()


if __name__ == "__main__":
    main()
