"""WSL2 environment self-check for ORBIT (Python 3.12, MuJoCo CPU, CUDA, EGL/OSMesa)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

_MINIMAL_MJCF = """
<mujoco model="env_check">
  <worldbody>
    <light pos="0 0 2"/>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.5">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>
""".strip()

_GL_PROBE_CODE = """
import json
import os
import mujoco

xml = %r
try:
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    renderer = mujoco.Renderer(model, height=64, width=64)
    renderer.update_scene(data)
    frame = renderer.render()
    renderer.close()
    print(json.dumps({
        "ok": True,
        "backend": os.environ.get("MUJOCO_GL"),
        "frame_shape": list(frame.shape),
        "error": None,
    }))
except Exception as exc:
    print(json.dumps({
        "ok": False,
        "backend": os.environ.get("MUJOCO_GL"),
        "frame_shape": None,
        "error": f"{type(exc).__name__}: {exc}",
    }))
""" % (_MINIMAL_MJCF,)


def check_python() -> dict[str, Any]:
    ver = sys.version_info
    return {
        "version": platform.python_version(),
        "executable": sys.executable,
        "is_py312": ver.major == 3 and ver.minor == 12,
    }


def check_filesystem() -> dict[str, Any]:
    cwd = str(Path.cwd().resolve())
    return {
        "cwd": cwd,
        "is_wsl_linux_fs": not cwd.startswith("/mnt/"),
    }


def _check_package(import_name: str) -> dict[str, Any]:
    try:
        mod = __import__(import_name)
        return {
            "available": True,
            "version": getattr(mod, "__version__", None),
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


_CPU_PROBE_CODE = """
import json
import mujoco

xml = %r
try:
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    print(json.dumps({
        "ok": True,
        "version": mujoco.__version__,
        "time_after_step": float(data.time),
        "error": None,
    }))
except Exception as exc:
    print(json.dumps({
        "ok": False,
        "version": None,
        "time_after_step": None,
        "error": f"{type(exc).__name__}: {exc}",
    }))
""" % (_MINIMAL_MJCF,)


def check_mujoco_cpu(timeout_s: float = 20.0) -> dict[str, Any]:
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    env.pop("PYOPENGL_PLATFORM", None)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _CPU_PROBE_CODE],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "version": None,
            "time_after_step": None,
            "error": f"TimeoutExpired after {timeout_s}s",
        }

    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if stdout_lines:
        try:
            return json.loads(stdout_lines[-1])
        except json.JSONDecodeError:
            pass

    stderr = proc.stderr.strip()
    return {
        "ok": False,
        "version": None,
        "time_after_step": None,
        "error": stderr or f"Subprocess exited with code {proc.returncode}",
    }


def check_cuda() -> dict[str, Any]:
    try:
        import torch

        available = bool(torch.cuda.is_available())
        devices: list[dict[str, Any]] = []
        if available:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_mib": int(props.total_memory // (1024 * 1024)),
                    }
                )
        return {
            "available": available,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "device_count": len(devices),
            "devices": devices,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "torch_version": None,
            "torch_cuda_version": None,
            "device_count": 0,
            "devices": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_mujoco_gl(backend: str, timeout_s: float = 20.0) -> dict[str, Any]:
    env = os.environ.copy()
    env.pop("PYOPENGL_PLATFORM", None)
    env["MUJOCO_GL"] = backend
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _GL_PROBE_CODE],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "backend": backend,
            "frame_shape": None,
            "error": f"TimeoutExpired after {timeout_s}s",
        }

    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if stdout_lines:
        try:
            return json.loads(stdout_lines[-1])
        except json.JSONDecodeError:
            pass

    stderr = proc.stderr.strip()
    return {
        "ok": False,
        "backend": backend,
        "frame_shape": None,
        "error": stderr or f"Subprocess exited with code {proc.returncode}",
    }


class GraphicsModes(NamedTuple):
    recommended_mode: str
    active_mode: str


def select_graphics_mode(
    requested_gl: str | None,
    egl_ok: bool,
    osmesa_ok: bool,
    cpu_ok: bool,
) -> GraphicsModes:
    """Choose MuJoCo rendering modes from probe results, without running any probe.

    recommended_mode is the best mode that works on this machine, in the order
    egl > osmesa > cpu_headless > unavailable.

    active_mode honours an explicit MUJOCO_GL request. A failed explicit request
    degrades to cpu_headless and never silently switches to the other GL backend.
    """
    if egl_ok:
        recommended_mode = "egl"
    elif osmesa_ok:
        recommended_mode = "osmesa"
    elif cpu_ok:
        recommended_mode = "cpu_headless"
    else:
        recommended_mode = "unavailable"

    if requested_gl == "egl":
        active_mode = "egl" if egl_ok else ("cpu_headless" if cpu_ok else "unavailable")
    elif requested_gl == "osmesa":
        active_mode = "osmesa" if osmesa_ok else ("cpu_headless" if cpu_ok else "unavailable")
    else:
        active_mode = recommended_mode

    return GraphicsModes(recommended_mode=recommended_mode, active_mode=active_mode)


def run_env_check() -> dict[str, Any]:
    py_info = check_python()
    fs_info = check_filesystem()
    mj_cpu = check_mujoco_cpu()
    cuda_info = check_cuda()

    packages = {
        "mujoco": {
            "available": bool(mj_cpu["ok"]),
            "version": mj_cpu["version"],
            "error": mj_cpu["error"],
        },
        "torch": _check_package("torch"),
        "warp": _check_package("warp"),
        "mjlab": _check_package("mjlab"),
    }

    requested_gl = os.environ.get("MUJOCO_GL")
    egl_probe = probe_mujoco_gl("egl")
    osmesa_probe = probe_mujoco_gl("osmesa")

    cpu_headless_fallback = bool(mj_cpu["ok"])
    modes = select_graphics_mode(
        requested_gl=requested_gl,
        egl_ok=bool(egl_probe["ok"]),
        osmesa_ok=bool(osmesa_probe["ok"]),
        cpu_ok=cpu_headless_fallback,
    )

    graphics = {
        "requested_mujoco_gl": requested_gl,
        "egl": egl_probe,
        "osmesa": osmesa_probe,
        "cpu_headless_fallback": cpu_headless_fallback,
        "recommended_mode": modes.recommended_mode,
        "active_mode": modes.active_mode,
    }

    overall_ok = bool(
        py_info["is_py312"]
        and fs_info["is_wsl_linux_fs"]
        and mj_cpu["ok"]
        and cuda_info["available"]
    )

    return {
        "overall_ok": overall_ok,
        "python": py_info,
        "filesystem": fs_info,
        "packages": packages,
        "mujoco_cpu": mj_cpu,
        "cuda": cuda_info,
        "graphics": graphics,
    }


def main() -> int:
    report = run_env_check()
    print(json.dumps(report, indent=2))
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
