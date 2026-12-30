"""Compshare (优云智算, compshare.cn) platform specifics, kept in one place.

Checked against the official docs on 2026-12-29:

- SSH login (container images: ``root``, port 23; system images: ``ubuntu``,
  port 22; other zones use a platform domain + mapped port from the console):
  https://www.compshare.cn/docs/operation/gpu/logininstance
- Data disk default mount path (``/cloud`` for container images, ``/data`` for
  system-image VMs): https://www.compshare.cn/docs/operation/gpu/disk
- Image / CUDA matrix (PyTorch 2.7.0 + CUDA 12.8 base image available):
  https://www.compshare.cn/docs/operation/gpu/community
- Zones with independent public IP and data disk support (华北二A / 上海二B):
  https://www.compshare.cn/docs/operation/introduce/region
- Recycling rules (pay-as-you-go shutdown: instance/system disk/EIP released on
  day 7, restarting resets the timer, attached data disks are only unmounted
  and keep billing; arrears: stopped at t0+1h, recycled at t0+24h):
  https://www.compshare.cn/docs/operation/charge/recycle
- FAQ (heartbeat ServerAliveInterval 30; shutdown frees CPU/GPU/RAM but extra
  disk space keeps billing; only 华北二A / 上海二B have standalone public IPs):
  https://www.compshare.cn/docs/operation/gpufaq

Items the docs do not settle are marked ``ASSUMPTION`` below.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DRIVER_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


@dataclass(frozen=True)
class GpuInfo:
    name: str
    driver_version: str
    memory: str

    @property
    def driver_major_minor(self) -> tuple[int, int]:
        match = _DRIVER_RE.search(self.driver_version)
        if match is None:
            raise ValueError(f"unrecognized NVIDIA driver version: {self.driver_version!r}")
        return int(match.group(1)), int(match.group(2))


@dataclass(frozen=True)
class CompsharePlatform:
    name: str = "compshare"
    display_name: str = "Compshare (优云智算)"
    # Container images mount the data disk at /cloud, system-image VMs at /data
    # (https://www.compshare.cn/docs/operation/gpu/disk). Order matters: the
    # base/community images recommended for training are container images.
    data_disk_candidates: tuple[str, ...] = ("/cloud", "/data")
    min_free_gb: int = 20
    cuda_requirement: str = "12.8"
    # ASSUMPTION: NVIDIA's CUDA 12.8 minimum Linux driver is 570.26; Compshare
    # docs list CUDA versions per image but not driver versions.
    min_driver_version: tuple[int, int] = (570, 26)
    python_version: str = "3.12"
    # ASSUMPTION: compshare docs do not document a PyPI mirror. Tsinghua's
    # public mirror is used for locked uv installs inside mainland China.
    pypi_mirror: str = "https://pypi.tuna.tsinghua.edu.cn/simple"
    # ASSUMPTION: docs do not state whether uv is preinstalled; install the
    # official standalone installer if missing.
    uv_install_command: str = "curl -LsSf https://astral.sh/uv/install.sh | sh"
    remote_root_name: str = "orbit-rw"
    ssh_heartbeat_interval: int = 30
    ssh_heartbeat_count: int = 3
    # ASSUMPTION: the docs only describe shutting down from the console or via
    # the StopCompShareInstance OpenAPI (which needs UCloud API keys). Phase 1
    # asks the container to power off over SSH only when the shutdown binary is
    # present; the CLI reports failure when it is missing or the request fails
    # and always asks the user to verify 已关机 in the console.
    shutdown_remote_command: str = (
        "if ! command -v shutdown >/dev/null 2>&1; then echo ORBIT_SHUTDOWN_MISSING; exit 127; fi; "
        "echo ORBIT_SHUTDOWN_STARTED; "
        "shutdown -h now; code=$?; echo ORBIT_SHUTDOWN_EXIT:$code; exit $code"
    )
    recycle_notes: tuple[str, ...] = (
        "Pay-as-you-go instance shut down with no arrears: instance, system disk and EIP are "
        "recycled at 12:00 on day 7 after shutdown (restarting resets the timer). Attached data "
        "disks are only unmounted, never recycled, and keep billing. "
        "https://compshare.cn/docs/operation/charge/recycle",
        "Arrears: service is stopped at t0+1h and resources are recycled at t0+24h. "
        "https://compshare.cn/docs/operation/charge/recycle",
        "Shutdown (关机) frees CPU/GPU/RAM and stops their billing; expanded system disk, data "
        "disk and images keep billing. https://compshare.cn/docs/operation/gpufaq",
        "System disk opt-in (--use-system-disk): results under /root/orbit-rw live on the instance system "
        "disk and are lost when the instance is recycled (7 days after a pay-as-you-go shutdown) or released; "
        "pull results before shutting down.",
    )

    def mirror_env(self) -> dict[str, str]:
        """Environment variables pointing uv/pip at the mainland PyPI mirror."""
        return {
            "UV_DEFAULT_INDEX": self.pypi_mirror,
            "PIP_INDEX_URL": self.pypi_mirror,
        }

    def gpu_probe_command(self) -> str:
        return "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"

    def parse_gpu_probe(self, output: str) -> GpuInfo:
        for line in output.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 3:
                return GpuInfo(name=parts[0], driver_version=parts[1], memory=parts[2])
        raise ValueError("nvidia-smi returned no GPU rows")

    def driver_supports_required_cuda(self, info: GpuInfo) -> bool:
        return info.driver_major_minor >= self.min_driver_version

    def disk_candidates(self) -> tuple[str, ...]:
        return self.data_disk_candidates


COMPSHARE = CompsharePlatform()
