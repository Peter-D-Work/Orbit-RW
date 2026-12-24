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

The grid lookup is cell-based.  Heightfields are sampled at cell centers at their
own resolution, so the error is bounded by the local slope times half a cell.
Boxes (terrain tiles, border, scene obstacles, tilted or Z-rotated) contribute only
where they cover a whole cell, which makes the map a lower bound at their edges:
it can read the floor within one cell of an obstacle edge but never reads ground
that is not there, so a standing robot is never misjudged as fallen.  Points outside every ground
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


def _box_aabb_xy(xpos: np.ndarray, xmat: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-frame XY bounding box (min, max) of a box geom."""
    rot = xmat.reshape(3, 3)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    corners = xpos + (signs * size) @ rot.T
    return corners[:, :2].min(axis=0), corners[:, :2].max(axis=0)


def _box_top_z(
    xpos: np.ndarray, xmat: np.ndarray, size: np.ndarray, px: np.ndarray, py: np.ndarray
) -> np.ndarray:
    """Exact world Z of the box's upper surface above each ``(px, py)``; ``-inf`` where uncovered.

    Intersects the vertical line through each point with the box in the box's local frame
    (slab method), so tilted and Z-rotated boxes are handled exactly.
    """
    rot = xmat.reshape(3, 3)
    dx = px - xpos[0]
    dy = py - xpos[1]
    z_lo = np.full(px.shape, -np.inf)
    z_hi = np.full(px.shape, np.inf)
    valid = np.ones(px.shape, dtype=bool)
    tol = 1e-9
    for axis in range(3):
        a = rot[0, axis] * dx + rot[1, axis] * dy  # (R^T (dx, dy, 0))_axis
        d = rot[2, axis]  # (R^T e_z)_axis
        half = float(size[axis])
        if abs(d) < 1e-9:
            valid &= np.abs(a) <= half + tol
        else:
            t0 = (-half - a) / d
            t1 = (half - a) / d
            z_lo = np.maximum(z_lo, np.minimum(t0, t1))
            z_hi = np.minimum(z_hi, np.maximum(t0, t1))
    valid &= z_lo <= z_hi + tol
    return np.where(valid, xpos[2] + z_hi, -np.inf)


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
    for gid in hfields:
        hid = model.geom_dataid[gid]
        sx, sy = model.hfield_size[hid, :2]
        nrow, ncol = int(model.hfield_nrow[hid]), int(model.hfield_ncol[hid])
        center = data.geom_xpos[gid, :2]
        lo = np.minimum(lo, center - (sx, sy))
        hi = np.maximum(hi, center + (sx, sy))
        resolution = min(resolution, 2 * sx / max(ncol - 1, 1), 2 * sy / max(nrow - 1, 1))
    for gid in boxes:
        box_lo, box_hi = _box_aabb_xy(data.geom_xpos[gid], data.geom_xmat[gid], model.geom_size[gid])
        lo = np.minimum(lo, box_lo)
        hi = np.maximum(hi, box_hi)
        # At least ~4 cells across the smallest box side so whole cells fit inside it.
        resolution = min(resolution, float(model.geom_size[gid, :2].min()) / 2.0)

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

    # Boxes contribute only where they cover a whole cell, with the lowest top surface over the
    # cell (the top of a convex body is concave in XY, so its minimum over a cell is at a cell
    # corner).  The map therefore never overestimates ground at box edges, so a robot beside an
    # obstacle is never judged "below ground"; within one cell of an edge it may read the floor.
    for gid in boxes:
        pos, mat, size = data.geom_xpos[gid], data.geom_xmat[gid], model.geom_size[gid]
        box_lo, box_hi = _box_aabb_xy(pos, mat, size)
        cx0 = max(int(np.floor((box_lo[0] - lo[0]) / resolution)), 0)
        cx1 = min(int(np.ceil((box_hi[0] - lo[0]) / resolution)), nx)
        cy0 = max(int(np.floor((box_lo[1] - lo[1]) / resolution)), 0)
        cy1 = min(int(np.ceil((box_hi[1] - lo[1]) / resolution)), ny)
        if cx0 >= cx1 or cy0 >= cy1:
            continue
        gx, gy = np.meshgrid(
            lo[0] + resolution * np.arange(cx0, cx1 + 1), lo[1] + resolution * np.arange(cy0, cy1 + 1)
        )
        corner_z = _box_top_z(pos, mat, size, gx, gy)
        cell_z = np.minimum.reduce(
            [corner_z[:-1, :-1], corner_z[:-1, 1:], corner_z[1:, :-1], corner_z[1:, 1:]]
        )
        window = heights[cy0:cy1, cx0:cx1]
        np.maximum(window, cell_z, out=window)

    if planes:
        np.maximum(heights, fallback, out=heights)
    heights[~np.isfinite(heights)] = fallback
    return GroundHeightMap(heights, (float(lo[0]), float(lo[1])), resolution, fallback)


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
