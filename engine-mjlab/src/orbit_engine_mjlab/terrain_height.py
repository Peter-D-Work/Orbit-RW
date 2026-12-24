"""Terrain-relative height lookup for fall terminations on procedural terrain.

``scene.reset.fall_height`` was historically compared with the robot's absolute
world Z.  On procedural terrain (``scene.terrain`` with a non-plane kind) the
ground is not at Z=0: a robot that falls on a raised slope may never trip an
absolute threshold, and one standing in a wave trough below Z=0 trips it
falsely.  This module rasterizes the static ground geometry of the compiled
MuJoCo model once at environment start and answers "ground height under this
XY" on the simulation device every step.

Ground geometry is every heightfield, box and plane geom welded to the world
body (terrain patches, terrain border, static scene obstacles).  Robot geoms
sit on bodies with their own free joint and are never included.

The grid lookup is cell-based at the finest heightfield resolution present
(or half the smallest box footprint for box-only terrain), so the error is
bounded by the local slope times half a cell.  Points outside every ground
footprint fall back to the highest horizontal plane, or Z=0 if there is none,
which matches the legacy absolute behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import torch

_MAX_GRID_CELLS = 4_000_000
"""Upper bound on raster cells (16 MB of float32); resolution coarsens beyond it."""

_MIN_RESOLUTION = 0.01
_DEFAULT_RESOLUTION = 0.05


@dataclass(frozen=True)
class GroundHeightMap:
    """Ground height raster ``heights[iy, ix]`` over an axis-aligned XY window."""

    heights: np.ndarray
    origin_xy: tuple[float, float]
    resolution: float
    fallback_height: float

    def height_at(self, xy: np.ndarray) -> np.ndarray:
        """CPU nearest-cell lookup for ``xy`` of shape ``[N, 2]`` (tests/diagnostics)."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        ny, nx = self.heights.shape
        ix = np.floor((xy[:, 0] - self.origin_xy[0]) / self.resolution).astype(np.int64)
        iy = np.floor((xy[:, 1] - self.origin_xy[1]) / self.resolution).astype(np.int64)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        out = np.full(xy.shape[0], self.fallback_height, dtype=np.float64)
        out[inside] = self.heights[iy[inside], ix[inside]]
        return out


def _world_welded_geoms(model: mujoco.MjModel) -> np.ndarray:
    welded = model.body_weldid[model.geom_bodyid] == 0
    kinds = np.isin(
        model.geom_type,
        (mujoco.mjtGeom.mjGEOM_HFIELD, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE),
    )
    return np.nonzero(welded & kinds)[0]


def _is_vertical_z(xmat: np.ndarray) -> bool:
    """True when the geom's local Z axis is world +Z (rotation about Z only)."""
    return bool(abs(xmat.reshape(3, 3)[2, 2] - 1.0) < 1e-9)


def _box_top_footprint(xpos: np.ndarray, xmat: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, float]:
    """XY corners of a box's top face (world frame) and its top Z.

    Boxes rotated only about Z are exact.  Other orientations use the world
    AABB top as a conservative (higher) estimate.
    """
    rot = xmat.reshape(3, 3)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    corners = xpos + (signs * size) @ rot.T
    top_z = float(corners[:, 2].max())
    if _is_vertical_z(xmat):
        top = corners[corners[:, 2] >= top_z - 1e-9][:, :2]
    else:
        top = corners[:, :2]
    return top, top_z


def build_ground_height_map(model: mujoco.MjModel, data: mujoco.MjData) -> GroundHeightMap:
    """Rasterize world-welded ground geoms of ``model`` (``data`` must be forwarded)."""
    geom_ids = _world_welded_geoms(model)
    planes: list[float] = []
    hfields: list[int] = []
    boxes: list[int] = []
    for gid in geom_ids:
        gtype = model.geom_type[gid]
        if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
            if _is_vertical_z(data.geom_xmat[gid]):
                planes.append(float(data.geom_xpos[gid, 2]))
        elif gtype == mujoco.mjtGeom.mjGEOM_HFIELD:
            hfields.append(int(gid))
        else:
            boxes.append(int(gid))
    fallback = max(planes) if planes else 0.0

    lo = np.array([np.inf, np.inf])
    hi = np.array([-np.inf, -np.inf])
    resolution = np.inf
    box_tops: list[tuple[np.ndarray, float]] = []
    for gid in hfields:
        hid = model.geom_dataid[gid]
        sx, sy = model.hfield_size[hid, :2]
        nrow, ncol = int(model.hfield_nrow[hid]), int(model.hfield_ncol[hid])
        center = data.geom_xpos[gid, :2]
        lo = np.minimum(lo, center - (sx, sy))
        hi = np.maximum(hi, center + (sx, sy))
        resolution = min(resolution, 2 * sx / max(ncol - 1, 1), 2 * sy / max(nrow - 1, 1))
    for gid in boxes:
        top, top_z = _box_top_footprint(data.geom_xpos[gid], data.geom_xmat[gid], model.geom_size[gid])
        box_tops.append((top, top_z))
        lo = np.minimum(lo, top.min(axis=0))
        hi = np.maximum(hi, top.max(axis=0))
        if not hfields:
            resolution = min(resolution, float(model.geom_size[gid, :2].min()))

    if not np.isfinite(lo).all():
        return GroundHeightMap(np.full((1, 1), fallback), (0.0, 0.0), 1.0, fallback)

    if not np.isfinite(resolution):
        resolution = _DEFAULT_RESOLUTION
    resolution = max(float(resolution), _MIN_RESOLUTION)
    extent = hi - lo
    while (int(extent[0] / resolution) + 1) * (int(extent[1] / resolution) + 1) > _MAX_GRID_CELLS:
        resolution *= 1.5
    nx = max(int(np.ceil(extent[0] / resolution - 1e-9)), 1)
    ny = max(int(np.ceil(extent[1] / resolution - 1e-9)), 1)
    # Cell-centered samples: a footprint edge aligned with the grid never lies on a sample.
    xs = lo[0] + resolution * (np.arange(nx) + 0.5)
    ys = lo[1] + resolution * (np.arange(ny) + 0.5)
    heights = np.full((ny, nx), -np.inf, dtype=np.float64)

    for gid in hfields:
        hid = model.geom_dataid[gid]
        sx, sy, sz = model.hfield_size[hid, :3]
        nrow, ncol = int(model.hfield_nrow[hid]), int(model.hfield_ncol[hid])
        adr = int(model.hfield_adr[hid])
        elev = np.asarray(model.hfield_data[adr : adr + nrow * ncol], dtype=np.float64).reshape(nrow, ncol)
        cx, cy, cz = data.geom_xpos[gid]
        ix0 = int(np.searchsorted(xs, cx - sx - 1e-9))
        ix1 = int(np.searchsorted(xs, cx + sx + 1e-9, side="right"))
        iy0 = int(np.searchsorted(ys, cy - sy - 1e-9))
        iy1 = int(np.searchsorted(ys, cy + sy + 1e-9, side="right"))
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        u = np.clip((xs[ix0:ix1] - (cx - sx)) / (2 * sx) * (ncol - 1), 0.0, ncol - 1)
        v = np.clip((ys[iy0:iy1] - (cy - sy)) / (2 * sy) * (nrow - 1), 0.0, nrow - 1)
        c0 = np.minimum(u.astype(np.int64), max(ncol - 2, 0))
        r0 = np.minimum(v.astype(np.int64), max(nrow - 2, 0))
        c1 = np.minimum(c0 + 1, ncol - 1)
        r1 = np.minimum(r0 + 1, nrow - 1)
        fu = (u - c0)[None, :]
        fv = (v - r0)[:, None]
        e = (
            elev[np.ix_(r0, c0)] * (1 - fu) * (1 - fv)
            + elev[np.ix_(r0, c1)] * fu * (1 - fv)
            + elev[np.ix_(r1, c0)] * (1 - fu) * fv
            + elev[np.ix_(r1, c1)] * fu * fv
        )
        window = heights[iy0:iy1, ix0:ix1]
        np.maximum(window, cz + e * sz, out=window)

    for top, top_z in box_tops:
        bx0, by0 = top.min(axis=0)
        bx1, by1 = top.max(axis=0)
        ix0 = int(np.searchsorted(xs, bx0 - 1e-9))
        ix1 = int(np.searchsorted(xs, bx1 + 1e-9, side="right"))
        iy0 = int(np.searchsorted(ys, by0 - 1e-9))
        iy1 = int(np.searchsorted(ys, by1 + 1e-9, side="right"))
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        window = heights[iy0:iy1, ix0:ix1]
        if len(top) == 4 and _is_axis_aligned_rect(top):
            np.maximum(window, top_z, out=window)
        else:
            gx, gy = np.meshgrid(xs[ix0:ix1], ys[iy0:iy1])
            inside = _points_in_convex_quad(np.stack([gx, gy], axis=-1), top)
            window[inside] = np.maximum(window[inside], top_z)

    if planes:
        np.maximum(heights, fallback, out=heights)
    heights[~np.isfinite(heights)] = fallback
    return GroundHeightMap(heights, (float(lo[0]), float(lo[1])), resolution, fallback)


def _is_axis_aligned_rect(points: np.ndarray) -> bool:
    return len(np.unique(np.round(points[:, 0], 9))) <= 2 and len(np.unique(np.round(points[:, 1], 9))) <= 2


def _points_in_convex_quad(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Mask of ``points[..., 2]`` inside the convex hull of 4 XY ``corners``."""
    center = corners.mean(axis=0)
    order = np.argsort(np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0]))
    quad = corners[order]
    inside = np.ones(points.shape[:-1], dtype=bool)
    for i in range(len(quad)):
        a, b = quad[i], quad[(i + 1) % len(quad)]
        cross = (b[0] - a[0]) * (points[..., 1] - a[1]) - (b[1] - a[1]) * (points[..., 0] - a[0])
        inside &= cross >= -1e-9
    return inside


class TerrainGroundHeight:
    """Device-side ground height lookup built from an environment's compiled model."""

    def __init__(self, ground: GroundHeightMap, device: str | torch.device) -> None:
        self.map = ground
        self._heights = torch.as_tensor(ground.heights, dtype=torch.float32, device=device)
        self._ny, self._nx = ground.heights.shape
        self._origin = torch.tensor(ground.origin_xy, dtype=torch.float32, device=device)
        self._inv_res = 1.0 / ground.resolution
        self._fallback = float(ground.fallback_height)

    @classmethod
    def from_env(cls, env: Any) -> TerrainGroundHeight:
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return cls(build_ground_height_map(model, data), env.device)

    def height_at(self, xy: torch.Tensor) -> torch.Tensor:
        """Ground height under ``xy`` of shape ``[N, 2]`` → ``[N]``."""
        idx = torch.floor((xy - self._origin) * self._inv_res).to(torch.long)
        ix, iy = idx[:, 0], idx[:, 1]
        inside = (ix >= 0) & (ix < self._nx) & (iy >= 0) & (iy < self._ny)
        flat = iy.clamp(0, self._ny - 1) * self._nx + ix.clamp(0, self._nx - 1)
        h = self._heights.reshape(-1)[flat]
        return torch.where(inside, h, torch.full_like(h, self._fallback))


class terrain_relative_height_below_minimum:
    """Termination: robot root/body height above the local ground is below ``minimum_height``.

    Class-based mjlab manager term (instantiated with ``(cfg, env)``); the ground
    raster is built once per environment.  ``body_slice`` selects a single body
    from ``body_link_pos_w`` when not using the root link.
    """

    def __init__(self, cfg: Any, env: Any) -> None:
        self._ground = TerrainGroundHeight.from_env(env)

    def __call__(
        self,
        env: Any,
        minimum_height: float,
        asset_cfg: Any,
        use_root: bool = True,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        if use_root:
            pos_w = asset.data.root_link_pos_w
        else:
            selected = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
            if selected.ndim == 3:
                if selected.shape[1] != 1:
                    raise ValueError(
                        f"Expected exactly 1 body for {asset_cfg.body_names!r}, got {selected.shape[1]}"
                    )
                selected = selected.squeeze(1)
            pos_w = selected
        ground = self._ground.height_at(pos_w[:, :2])
        return (pos_w[:, 2] - ground) < minimum_height
