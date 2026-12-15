"""CPU short smoke probe for Task Studio (no RL training loop).

Loads the bound model, applies TaskRevision scene physics knobs, and steps
MuJoCo on CPU. Full experiment smoke (64 envs / 5 iters) remains Experiment
Manager territory; this gate proves the task+model physics path is runnable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco

from orbit_backend.tasks.scene import TaskScene


@dataclass(frozen=True)
class CpuSmokeProbe:
    steps: int
    sim_time: float


def run_cpu_smoke(*, model: Any, scene: TaskScene, steps: int) -> CpuSmokeProbe:
    """Apply scene physics and step the compiled model on CPU."""
    if steps < 1:
        raise ValueError("steps must be >= 1")

    model.opt.timestep = float(scene.physics.timestep)
    model.opt.gravity[:] = [
        float(scene.physics.gravity.x),
        float(scene.physics.gravity.y),
        float(scene.physics.gravity.z),
    ]

    data = mujoco.MjData(model)
    init = scene.robot_init
    if model.nq >= 7:
        # Common free-root layout: pos(3) + quat(4) at the start of qpos.
        data.qpos[0] = float(init.position.x)
        data.qpos[1] = float(init.position.y)
        data.qpos[2] = float(init.position.z)
        data.qpos[3] = float(init.orientation.w)
        data.qpos[4] = float(init.orientation.x)
        data.qpos[5] = float(init.orientation.y)
        data.qpos[6] = float(init.orientation.z)
    mujoco.mj_forward(model, data)

    for _ in range(steps):
        mujoco.mj_step(model, data)

    return CpuSmokeProbe(steps=steps, sim_time=float(data.time))
