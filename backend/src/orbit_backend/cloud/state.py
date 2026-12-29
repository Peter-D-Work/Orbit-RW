"""Local state for orbit-cloud instances. Never stores passwords or tokens."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.target import SshTarget


def utcnow_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def state_home(env: dict[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    raw = (source.get("ORBIT_CLOUD_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.home() / ".orbit-cloud").resolve()


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    _ensure_private_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


@dataclass
class InstanceState:
    instance_id: str
    user: str
    host: str
    port: int
    key_path: str
    data_disk: str
    remote_root: str
    code_dir: str
    workspace_dir: str
    run_dir: str
    remote_port: int
    local_port: int
    created_at: str
    updated_at: str
    known_hosts_path: str = ""
    last_pull: dict[str, Any] | None = None
    last_shutdown: dict[str, Any] | None = None

    @property
    def backend_dir(self) -> str:
        return f"{self.code_dir}/backend"

    @property
    def engine_dir(self) -> str:
        return f"{self.code_dir}/engine-mjlab"

    @property
    def frontend_dist(self) -> str:
        return f"{self.code_dir}/frontend/dist"

    @property
    def backend_python(self) -> str:
        return f"{self.backend_dir}/.venv/bin/python"

    @property
    def engine_python(self) -> str:
        return f"{self.engine_dir}/.venv/bin/python"

    @property
    def pid_file(self) -> str:
        return f"{self.run_dir}/workbench.pid"

    @property
    def log_file(self) -> str:
        return f"{self.run_dir}/workbench.log"

    @property
    def deps_marker_file(self) -> str:
        return f"{self.run_dir}/deps.marker"

    def target(self) -> SshTarget:
        return SshTarget(user=self.user, host=self.host, port=self.port)

    def known_hosts(self, home: Path) -> Path:
        if self.known_hosts_path:
            return Path(self.known_hosts_path)
        return home / "known_hosts"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InstanceState:
        fields = {
            "instance_id", "user", "host", "port", "key_path", "data_disk", "remote_root",
            "code_dir", "workspace_dir", "run_dir", "remote_port", "local_port",
            "created_at", "updated_at",
        }
        missing = fields - set(data)
        if missing:
            raise CloudError(f"state file is missing fields: {', '.join(sorted(missing))}")
        return cls(
            **{name: data[name] for name in fields},
            known_hosts_path=str(data.get("known_hosts_path") or ""),
            last_pull=data.get("last_pull"),
            last_shutdown=data.get("last_shutdown"),
        )


def instance_file(state_home_path: Path, instance_id: str) -> Path:
    return state_home_path / "instances" / f"{instance_id}.json"


def save_instance(state: InstanceState, home: Path) -> Path:
    state.updated_at = utcnow_iso()
    path = instance_file(home, state.instance_id)
    _write_json_atomic(path, state.to_dict())
    _write_json_atomic(home / "current.json", {"instance_id": state.instance_id})
    return path


def load_instance(instance_id: str, home: Path) -> InstanceState:
    path = instance_file(home, instance_id)
    if not path.is_file():
        raise CloudError(f"no orbit-cloud state for instance {instance_id}")
    return InstanceState.from_dict(json.loads(path.read_text(encoding="utf-8")))


def load_current(home: Path) -> InstanceState:
    pointer = home / "current.json"
    if not pointer.is_file():
        raise CloudError("no cloud instance recorded; run `orbit-cloud up \"ssh -p <port> <user>@<host>\"` first")
    data = json.loads(pointer.read_text(encoding="utf-8"))
    instance_id = data.get("instance_id")
    if not isinstance(instance_id, str) or not instance_id:
        raise CloudError("current instance pointer is invalid")
    return load_instance(instance_id, home)
