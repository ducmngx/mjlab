"""The real robot's elevation map, emulated on GPU: the head L1's beams cast
against a terrain heightfield, then ``elevation_grid``'s cell rules.

On the robot the impact model reads ``/local_elevation/grid``, built by
``nav_loc_localization/elevation_grid.py`` (fim-nav, the collaborator's
stack) from the Unitree L1 cloud. That map only knows the cells the L1's
sparse beams actually hit recently: about 55% of the model's 3.2 m crop,
against ~90% for ``failbench.sensing``'s geometric visibility. This module
reproduces it in batch, for training data:

1. Beams (``L1Pattern``): the two-motor scan of the collaborator's
   ``go2_loc_mujoco/lidar_profiles.py`` profile "l1" (mirror 180 Hz, core
   11.0769 Hz, 43.2 kHz shots, 15 Hz frames of 2,880 shots, half leave the
   window; golden-ratio phase drift, the per-sweep azimuth quantiles and the
   sweep tilt measured on a real Go2). Vendored here (numpy, same formulas)
   because that file lives in the ROS workspace. Each step's shots are cast
   from that step's pose, as their MuJoCo node does.
2. Casting (``cast``): a Warp kernel marches every ray through a world
   heightfield (``HeightWorld``, built by casting straight down on any
   MjModel) and stops at the first cell it passes under; the legs
   (``elevation_grid``'s capsules, posed from the joint angles) occlude, and
   ground hits inside the capsules + 3 cm are dropped, as its leg
   self-filter does.
3. Grid (``grid_at``): ``elevation_grid``'s rules at a publish time: a
   4 x 4 m window at 0.10 m in odom, axis-aligned, 3 m ahead / 1 m behind,
   recentred in 0.5 m steps (cells that leave it are lost); returns within
   1.5 m of the base height; a cell keeps its newest 4 bins of 0.25 s, is
   dropped 3 s after its newest return; ground = the 2nd-lowest return from
   3 returns, else the lowest. A frame counts once it has been received
   (its last shot + one control step).

Not modelled: range noise, the half-sweep bias and range lattice (mm, and
the model does not read heights at that level), odometry drift (the map is
built in the world frame), the upper-bound and slope layers.
"""

# Warp kernels: pyright reads wp types as their Python stubs.
# pyright: reportCallIssue=false, reportArgumentType=false, reportOperatorIssue=false

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
import warp as wp

# --- profile "l1" (lidar_profiles.py, 2026-09-25) ---------------------------
MIRROR_HZ = 180.0
CORE_HZ = 11.0769
SHOT_HZ = 43200
FRAME_SHOTS = 2880  # 15 Hz
SHOTS_PER_REV = 240
PHASE_DRIFT = 0.6180339887498949
SWEEP_TILT_DEG = 0.107
SHOT_LAT_JITTER_DEG = 0.025
SWEEP_AZ_QUANTILES = (
  (0, -17.094), (0.005, -17.094), (0.01, -10.467), (0.025, -6.817),
  (0.05, -3.028), (0.1, -0.846), (0.15, -0.495), (0.2, -0.346),
  (0.25, -0.253), (0.3, -0.186), (0.35, -0.127), (0.4, -0.078),
  (0.45, -0.041), (0.5, 0), (0.55, 0.036), (0.6, 0.076), (0.65, 0.12),
  (0.7, 0.173), (0.75, 0.239), (0.8, 0.32), (0.85, 0.46), (0.9, 0.706),
  (0.95, 2.599), (0.975, 6.189), (0.99, 9.767), (0.995, 12.136), (1, 12.136),
)  # fmt: skip
MOUNT_XYZ = (0.28945, 0.0, -0.046825)
MOUNT_PITCH = 2.8782  # URDF radar_joint rpy (0, 2.8782, 0): upside down
OPTICAL_CENTRE = (0.0, 0.0, 0.0444)
MIN_RANGE = wp.constant(0.05)
MAX_RANGE = wp.constant(30.0)

# --- elevation_grid leg model (Go2 kinematics, base frame) ------------------
# (leg, hip x, hip y, thigh y offset); joints in elevation_grid's JOINTS order:
# hips FL FR RL RR, then thighs, then calves.
LEGS = (
  (0.1934, 0.0465, 0.0955),
  (0.1934, -0.0465, -0.0955),
  (-0.1934, 0.0465, 0.0955),
  (-0.1934, -0.0465, -0.0955),
)
CAPSULE_R = (0.075, 0.040, 0.032)  # thigh-thigh30, thigh30-calf, calf-foot
SELF_FILTER_MARGIN = 0.03
LINK = 0.213


@dataclass(frozen=True)
class GridCfg:
  """``elevation_grid`` parameters (its launch defaults)."""

  ahead: float = 3.0
  behind: float = 1.0
  res: float = 0.10
  max_age: float = 3.0
  recentre_step: float = 0.5
  z_band: float = 1.5
  bin_s: float = 0.25
  window_bins: int = 4
  robust_min_count: int = 3

  @property
  def size(self) -> float:
    return self.ahead + self.behind

  @property
  def n(self) -> int:
    return int(round(self.size / self.res))


# --- beams ------------------------------------------------------------------


def two_motor_directions(n0: int, n1: int) -> tuple[np.ndarray, np.ndarray]:
  """Effective shots among n0 .. n1 - 1: sensor-frame unit directions (m, 3)
  and shot index (m,). ``lidar_profiles.two_motor_directions`` with the "l1"
  profile (no along-sweep jitter)."""
  P = SHOTS_PER_REV
  n = np.arange(int(n0), int(n1), dtype=np.int64)
  rev, slot = n // P, n % P
  a = (2.0 * np.pi / P) * (slot + 0.5 + np.mod(rev * PHASE_DRIFT, 1.0))
  b = 2.0 * np.pi * np.mod(n * (CORE_HZ / SHOT_HZ), 1.0)
  lat = np.zeros(n.shape)
  d2r = np.pi / 180.0
  qp = np.array([v[0] for v in SWEEP_AZ_QUANTILES])
  qv = np.array([v[1] for v in SWEEP_AZ_QUANTILES])
  revs, first = np.unique(rev, return_index=True)
  ends = np.append(first[1:], n.size)
  for r_, lo, hi in zip(revs, first, ends, strict=True):
    rg = np.random.default_rng((0, int(r_)))
    g = rg.standard_normal(1 + 2 * P)
    b[lo:hi] += np.interp(rg.random(), qp, qv) * d2r
    lat[lo:hi] = g[1 + P + slot[lo:hi]] * SHOT_LAT_JITTER_DEG * d2r
  sa, ca = np.sin(a), np.cos(a)
  eps = np.radians(SWEEP_TILT_DEG)
  u = np.stack([ca, sa * np.sin(eps) + lat, sa * np.cos(eps)], axis=-1)
  u /= np.linalg.norm(u, axis=1, keepdims=True)
  cb, sb = np.cos(b), np.sin(b)
  d = np.stack(
    [cb * u[:, 0] - sb * u[:, 1], sb * u[:, 0] + cb * u[:, 1], u[:, 2]], axis=-1
  )
  keep = d[:, 2] > 0.0
  return d[keep], n[keep]


class L1Pattern:
  """A table of the effective shots of ``seconds`` of scanning, in the base
  frame (mount rotation applied), indexed by shot number."""

  def __init__(self, seconds: float = 20.0, device: str = "cuda"):
    n1 = int(round(seconds * SHOT_HZ))
    n1 -= n1 % FRAME_SHOTS
    d, shot = two_motor_directions(0, n1)
    c, s = math.cos(MOUNT_PITCH), math.sin(MOUNT_PITCH)
    r_mount = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    self.num_shots = n1
    self.dirs_b = torch.as_tensor(d @ r_mount.T, dtype=torch.float32, device=device)
    self.shot = torch.as_tensor(shot, device=device)
    self.origin_b = torch.as_tensor(
      np.asarray(MOUNT_XYZ) + r_mount @ np.asarray(OPTICAL_CENTRE),
      dtype=torch.float32,
      device=device,
    )


# --- terrain ----------------------------------------------------------------


@dataclass
class HeightWorld:
  """World heightfield: ``h[r, c]`` is the top surface over the cell
  [x0 + c res, +res) x [y0 + r res, +res); -inf where nothing is."""

  h: torch.Tensor
  x0: float
  y0: float
  res: float

  @staticmethod
  def from_model(
    m: mujoco.MjModel,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    res: float = 0.02,
    groups: tuple[int, ...] = (0, 1),
    z_top: float = 20.0,
    device: str = "cuda",
  ) -> HeightWorld:
    """Cast straight down at every cell centre on the geoms of ``groups``."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    xs = xlim[0] + (np.arange(int(math.ceil((xlim[1] - xlim[0]) / res))) + 0.5) * res
    ys = ylim[0] + (np.arange(int(math.ceil((ylim[1] - ylim[0]) / res))) + 0.5) * res
    gs = np.zeros(6, np.uint8)
    gs[list(groups)] = 1
    out = np.empty((len(ys), len(xs)))
    down = np.array([0.0, 0.0, -1.0])
    gid = np.zeros(1, np.int32)
    for r, y in enumerate(ys):
      for c, x in enumerate(xs):
        dist = mujoco.mj_ray(m, d, np.array([x, y, z_top]), down, gs, 1, -1, gid)  # type: ignore
        out[r, c] = z_top - dist if dist >= 0 else -np.inf
    return HeightWorld(
      torch.as_tensor(out, dtype=torch.float32, device=device),
      float(xlim[0]),
      float(ylim[0]),
      res,
    )

  @staticmethod
  def from_geoms(
    m: mujoco.MjModel,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    res: float = 0.02,
    groups: tuple[int, ...] = (0, 1),
    device: str = "cuda",
  ) -> HeightWorld:
    """``from_model`` by rasterising the geoms' top surfaces on GPU: boxes
    and heightfields turned only about z (mjlab's terrains); any other geom
    of ``groups`` raises. Each cell takes the surface at its centre."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    nx = int(math.ceil((xlim[1] - xlim[0]) / res))
    ny = int(math.ceil((ylim[1] - ylim[0]) / res))
    out = torch.full((ny, nx), -math.inf, device=device)
    for g in range(m.ngeom):
      if m.geom_group[g] not in groups:
        continue
      typ = m.geom_type[g]
      rot = d.geom_xmat[g].reshape(3, 3)
      if abs(rot[2, 2]) < 0.9999:
        raise ValueError(f"geom {g} is tilted; use from_model")
      size, pos = m.geom_size[g], d.geom_xpos[g]
      hid, top = -1, 0.0
      if typ == mujoco.mjtGeom.mjGEOM_BOX:
        hx, hy, top = size[0], size[1], pos[2] + size[2]
      elif typ == mujoco.mjtGeom.mjGEOM_HFIELD:
        hid = m.geom_dataid[g]
        hx, hy = m.hfield_size[hid][:2]
      elif typ == mujoco.mjtGeom.mjGEOM_PLANE and size[0] == 0:
        raise ValueError("infinite plane: use from_model")
      else:
        raise ValueError(f"geom {g}: type {typ} not rasterised; use from_model")
      ext = (
        abs(rot[0, 0]) * hx + abs(rot[0, 1]) * hy,
        abs(rot[1, 0]) * hx + abs(rot[1, 1]) * hy,
      )
      c0 = max(int((pos[0] - ext[0] - xlim[0]) / res), 0)
      c1 = min(int(math.ceil((pos[0] + ext[0] - xlim[0]) / res)) + 1, nx)
      r0 = max(int((pos[1] - ext[1] - ylim[0]) / res), 0)
      r1 = min(int(math.ceil((pos[1] + ext[1] - ylim[0]) / res)) + 1, ny)
      if c0 >= c1 or r0 >= r1:
        continue
      xs = xlim[0] + (torch.arange(c0, c1, device=device) + 0.5) * res - pos[0]
      ys = ylim[0] + (torch.arange(r0, r1, device=device) + 0.5) * res - pos[1]
      yy, xx = torch.meshgrid(ys, xs, indexing="ij")
      lx = rot[0, 0] * xx + rot[1, 0] * yy  # world -> geom frame (R^T)
      ly = rot[0, 1] * xx + rot[1, 1] * yy
      inside = (lx.abs() <= hx) & (ly.abs() <= hy)
      if typ == mujoco.mjtGeom.mjGEOM_BOX:
        h = torch.full_like(lx, float(top))
      else:
        nr, nc = int(m.hfield_nrow[hid]), int(m.hfield_ncol[hid])
        adr = int(m.hfield_adr[hid])
        data = torch.as_tensor(
          m.hfield_data[adr : adr + nr * nc].reshape(nr, nc), device=device
        ).float()
        u = ((lx + hx) / (2 * hx) * (nc - 1)).clamp(0, nc - 1.0001)
        v = ((ly + hy) / (2 * hy) * (nr - 1)).clamp(0, nr - 1.0001)
        i, j = v.long(), u.long()
        fu, fv = u - j, v - i
        hv = (
          data[i, j] * (1 - fu) * (1 - fv) + data[i, j + 1] * fu * (1 - fv)
          + data[i + 1, j] * (1 - fu) * fv + data[i + 1, j + 1] * fu * fv
        )  # fmt: skip
        h = pos[2] + hv * float(m.hfield_size[hid][2])
      blk = out[r0:r1, c0:c1]
      out[r0:r1, c0:c1] = torch.where(inside, torch.maximum(blk, h), blk)
    return HeightWorld(out, float(xlim[0]), float(ylim[0]), res)

  def lookup(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    c = torch.floor((x - self.x0) / self.res).long()
    r = torch.floor((y - self.y0) / self.res).long()
    ok = (r >= 0) & (r < self.h.shape[0]) & (c >= 0) & (c < self.h.shape[1])
    v = self.h[r.clamp(0, self.h.shape[0] - 1), c.clamp(0, self.h.shape[1] - 1)]
    return torch.where(ok, v, torch.full_like(v, float("nan")))


# --- casting ----------------------------------------------------------------


@wp.func
def _hf(
  hf: wp.array2d(dtype=wp.float32),  # type: ignore
  x0: float,
  y0: float,
  res: float,
  p: wp.vec3,
) -> float:
  c = int(wp.floor((p[0] - x0) / res))
  r = int(wp.floor((p[1] - y0) / res))
  if r < 0 or r >= hf.shape[0] or c < 0 or c >= hf.shape[1]:
    return -1.0e9
  return hf[r, c]


@wp.func
def _capsule(ro: wp.vec3, rd: wp.vec3, a: wp.vec3, b: wp.vec3, rad: float) -> float:
  """Distance along the ray to a capsule's surface, -1 if missed (Quilez)."""
  ba = b - a
  oa = ro - a
  baba = wp.dot(ba, ba)
  bard = wp.dot(ba, rd)
  baoa = wp.dot(ba, oa)
  rdoa = wp.dot(rd, oa)
  oaoa = wp.dot(oa, oa)
  qa = baba - bard * bard
  qb = baba * rdoa - baoa * bard
  qc = baba * oaoa - baoa * baoa - rad * rad * baba
  h = qb * qb - qa * qc
  if h < 0.0:
    return -1.0
  t = (-qb - wp.sqrt(h)) / wp.max(qa, 1.0e-12)
  y = baoa + t * bard
  if y > 0.0 and y < baba:
    return t
  oc = oa
  if y >= baba:
    oc = ro - b
  qb = wp.dot(rd, oc)
  qc = wp.dot(oc, oc) - rad * rad
  h = qb * qb - qc
  if h > 0.0:
    return -qb - wp.sqrt(h)
  return -1.0


@wp.kernel
def _cast_kernel(
  hf: wp.array2d(dtype=wp.float32),  # type: ignore
  x0: float,
  y0: float,
  res: float,
  hmax: float,
  org: wp.array(dtype=wp.vec3),  # type: ignore
  dirs: wp.array(dtype=wp.vec3),  # type: ignore
  pose: wp.array(dtype=wp.int32),  # type: ignore
  cap_a: wp.array2d(dtype=wp.vec3),  # type: ignore
  cap_b: wp.array2d(dtype=wp.vec3),  # type: ignore
  cap_r: wp.array(dtype=wp.float32),  # type: ignore
  step: float,
  reach: float,
  out: wp.array(dtype=wp.float32),  # type: ignore
):
  i = wp.tid()
  o = org[i]
  d = dirs[i]
  dxy = wp.sqrt(d[0] * d[0] + d[1] * d[1])
  tend = float(MAX_RANGE)
  if dxy > 1.0e-6:
    tend = wp.min(tend, reach / dxy)
  t_hit = float(-1.0)
  prev = float(MIN_RANGE)
  t = float(MIN_RANGE)
  while t <= tend:
    p = o + d * t
    if d[2] >= 0.0 and p[2] > hmax:
      break
    if p[2] <= _hf(hf, x0, y0, res, p):
      lo = prev
      hi = t
      for _k in range(8):
        mid = 0.5 * (lo + hi)
        if (o + d * mid)[2] <= _hf(hf, x0, y0, res, o + d * mid):
          hi = mid
        else:
          lo = mid
      t_hit = hi
      break
    prev = t
    t += step
  if t_hit > 0.0 and cap_a.shape[1] > 0:
    k = pose[i]
    for j in range(cap_a.shape[1]):
      tc = _capsule(o, d, cap_a[k, j], cap_b[k, j], cap_r[j])
      if tc > 0.0 and tc < t_hit:
        t_hit = -1.0
        break
  out[i] = t_hit


def quat_mat(q: torch.Tensor) -> torch.Tensor:
  """[..., 4] (w, x, y, z) -> [..., 3, 3] body -> world."""
  w, x, y, z = q.unbind(-1)
  return torch.stack(
    [
      1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ],
    -1,
  ).reshape(*q.shape[:-1], 3, 3)  # fmt: skip


def _rx(a: torch.Tensor) -> torch.Tensor:
  c, s, o, z = a.cos(), a.sin(), torch.ones_like(a), torch.zeros_like(a)
  return torch.stack([o, z, z, z, c, -s, z, s, c], -1).reshape(*a.shape, 3, 3)


def _ry(a: torch.Tensor) -> torch.Tensor:
  c, s, o, z = a.cos(), a.sin(), torch.ones_like(a), torch.zeros_like(a)
  return torch.stack([c, z, s, z, o, z, -s, z, c], -1).reshape(*a.shape, 3, 3)


def leg_capsules(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Joint angles [..., 12] (elevation_grid order) -> capsule ends a, b
  [..., 12, 3] in the base frame (``ElevationGrid.capsules_from``)."""
  a_list, b_list = [], []
  down = q.new_tensor([0.0, 0.0, -LINK])
  for k, (hx, hy, ty) in enumerate(LEGS):
    rx = _rx(q[..., k])
    thigh = q.new_tensor([hx, hy, 0.0]) + rx @ q.new_tensor([0.0, ty, 0.0])
    r1 = rx @ _ry(q[..., 4 + k])
    calf = thigh + r1 @ down
    foot = calf + (r1 @ _ry(q[..., 8 + k])) @ down
    t30 = thigh + 0.3 * (calf - thigh)
    a_list += [thigh, t30, calf]
    b_list += [t30, calf, foot]
  return torch.stack(a_list, -2), torch.stack(b_list, -2)


@dataclass
class Hits:
  """L1 returns of a batch of robots (world frame)."""

  robot: torch.Tensor  # [M] long
  t: torch.Tensor  # [M] shot time (s)
  frame: torch.Tensor  # [M] long, frame number on the robot's shot clock
  xyz: torch.Tensor  # [M, 3]


def cast(
  world: HeightWorld,
  pattern: L1Pattern,
  pos: torch.Tensor,
  quat: torch.Tensor,
  joints: torch.Tensor,
  t0: torch.Tensor,
  dt: float,
  shot0: torch.Tensor,
  step: float = 0.01,
  reach: float = 4.5,
  chunk_rays: int = 2**22,
  leg_scale: float = 0.4,
) -> Hits:
  """L1 returns of R robots over K control steps.

  pos [R, K, 3], quat [R, K, 4] (w, x, y, z), joints [R, K, 12] (elevation
  grid order) at times t0[R] + k dt. Robot r's shot clock starts at table
  shot ``shot0[r]``, a multiple of ``FRAME_SHOTS`` (its time t0[r]); step k
  casts the shots fired in (t_{k-1}, t_k] from pose k. ``reach``: rays stop
  this far from the sensor horizontally (the grid window is 4 m).
  """
  wp.init()
  dev = pos.device
  r_count, k_count = pos.shape[:2]
  if pattern.num_shots < int(shot0.max()) + (k_count + 1) * dt * SHOT_HZ:
    raise ValueError("pattern table too short for this horizon")
  # Shot range of each step on the robot's clock: (n(k-1), n(k)].
  k = torch.arange(k_count, device=dev)
  n_hi = shot0[:, None] + torch.floor(k[None] * dt * SHOT_HZ).long()
  n_lo = torch.cat([shot0[:, None] - 1, n_hi[:, :-1]], 1)
  e_lo = torch.searchsorted(pattern.shot, n_lo + 1)
  e_hi = torch.searchsorted(pattern.shot, n_hi + 1)
  cnt = (e_hi - e_lo).reshape(-1)
  pose_id = torch.repeat_interleave(torch.arange(r_count * k_count, device=dev), cnt)
  start = torch.repeat_interleave(e_lo.reshape(-1) - torch.cumsum(cnt, 0) + cnt, cnt)
  row = start + torch.arange(pose_id.numel(), device=dev)
  rmat = quat_mat(quat.reshape(-1, 4))  # [RK, 3, 3]
  p = pos.reshape(-1, 3)
  org_all = p + rmat @ pattern.origin_b
  a_b, b_b = leg_capsules(joints.reshape(-1, 12))
  cap_a = (rmat[:, None] @ a_b[..., None])[..., 0] + p[:, None]
  cap_b = (rmat[:, None] @ b_b[..., None])[..., 0] + p[:, None]
  # capsules leg by leg: (thigh-t30, t30-calf, calf-foot) x 4
  cap_r = torch.tensor(CAPSULE_R * 4, device=dev, dtype=torch.float32)
  hmax = float(world.h[torch.isfinite(world.h)].max()) + 0.05
  hf = wp.from_torch(world.h.contiguous())
  nc = cap_a.shape[1] if leg_scale > 0 else 0
  wa = wp.from_torch(cap_a[:, :nc].contiguous(), dtype=wp.vec3)
  wb = wp.from_torch(cap_b[:, :nc].contiguous(), dtype=wp.vec3)
  wr = wp.from_torch((cap_r * leg_scale).contiguous())
  parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
  for s in range(0, pose_id.numel(), chunk_rays):
    sl = slice(s, s + chunk_rays)
    pid, rw = pose_id[sl], row[sl]
    o = org_all[pid].contiguous()
    d = (rmat[pid] @ pattern.dirs_b[rw][..., None])[..., 0].contiguous()
    dist = torch.empty(pid.numel(), device=dev)
    wp.launch(
      _cast_kernel,
      dim=pid.numel(),
      inputs=[
        hf, world.x0, world.y0, world.res, hmax,
        wp.from_torch(o, dtype=wp.vec3), wp.from_torch(d, dtype=wp.vec3),
        wp.from_torch(pid.int().contiguous()), wa, wb, wr, step, reach,
      ],
      outputs=[wp.from_torch(dist)],
      device=str(dev),
    )  # fmt: skip
    hit = dist > 0
    pid, rw = pid[hit], rw[hit]
    xyz = o[hit] + d[hit] * dist[hit, None]
    del o, d, dist
    # Leg self-filter: drop returns inside the capsules + margin.
    own = _inside(xyz, cap_a[pid], cap_b[pid], cap_r + SELF_FILTER_MARGIN)
    parts.append((pid[~own], rw[~own], xyz[~own]))
  pid, rw, xyz = (torch.cat(x) for x in zip(*parts, strict=True))
  robot = pid // k_count
  shot = pattern.shot[rw] - shot0[robot]
  t = t0[robot] + shot.double() / SHOT_HZ
  return Hits(robot, t, shot // FRAME_SHOTS, xyz)


def _inside(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, r: torch.Tensor):
  ab = b - a
  d = p[:, None] - a
  t = ((d * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-12)).clamp(0, 1)
  dist2 = ((d - t[..., None] * ab) ** 2).sum(-1)
  return (dist2 <= r * r).any(-1)


# --- elevation_grid ---------------------------------------------------------


def frame_windows(
  pos: torch.Tensor, quat: torch.Tensor, t0: torch.Tensor, dt: float, num_frames: int,
  cfg: GridCfg,
) -> dict[str, torch.Tensor]:  # fmt: skip
  """Per robot and frame f: receipt time, base pose at the frame stamp and
  the window origin (cell units) after the frame's ``ensure_origin``."""
  r_count, k_count = pos.shape[:2]
  dev = pos.device
  f = torch.arange(num_frames, device=dev)
  start = f * FRAME_SHOTS / SHOT_HZ  # relative to t0
  end = (f + 1) * FRAME_SHOTS / SHOT_HZ
  k_stamp = torch.ceil(start / dt - 1e-9).long().clamp(max=k_count - 1)
  k_recv = (torch.ceil(end / dt - 1e-9).long() + 1).clamp(max=k_count - 1)
  recv = t0[:, None] + k_recv[None].double() * dt
  bpos = pos[:, k_stamp]  # [R, F, 3]
  rm = quat_mat(quat[:, k_stamp])
  yaw = torch.atan2(rm[..., 1, 0], rm[..., 0, 0])
  off = 0.5 * (cfg.ahead - cfg.behind)
  cx = bpos[..., 0] + off * yaw.cos()
  cy = bpos[..., 1] + off * yaw.sin()
  want_x = torch.floor((cx - cfg.size / 2) / cfg.res).long()
  want_y = torch.floor((cy - cfg.size / 2) / cfg.res).long()
  ox = torch.empty_like(want_x)
  oy = torch.empty_like(want_y)
  cur_x, cur_y = want_x[:, 0], want_y[:, 0]
  step = cfg.recentre_step / cfg.res
  for i in range(num_frames):
    move = ((want_x[:, i] - cur_x).abs() >= step) | (
      (want_y[:, i] - cur_y).abs() >= step
    )
    cur_x = torch.where(move, want_x[:, i], cur_x)
    cur_y = torch.where(move, want_y[:, i], cur_y)
    ox[:, i], oy[:, i] = cur_x, cur_y
  return dict(recv=recv, cx=cx, cy=cy, bz=bpos[..., 2], ox=ox, oy=oy)


def grid_at(
  hits: Hits, win: dict[str, torch.Tensor], publish_t: torch.Tensor, cfg: GridCfg,
  lookback_frames: int = 75,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
  """The /local_elevation/grid each robot publishes at publish_t[R]:
  heights [R, n, n] (rows = y, NaN unknown) and the window origin [R, 2]
  (cell units: x, y)."""
  r_count = publish_t.shape[0]
  n, dev = cfg.n, publish_t.device
  got = win["recv"] <= publish_t[:, None]  # frames integrated by then
  last = got.long().cumsum(1).argmax(1)  # index of the newest such frame
  ar = torch.arange(r_count, device=dev)
  ox_p, oy_p = win["ox"][ar, last], win["oy"][ar, last]
  # Window intersection from frame f to the publish frame (suffix over f).
  big = torch.iinfo(torch.long).max // 4
  f_idx = torch.arange(win["ox"].shape[1], device=dev)
  live = (f_idx[None] <= last[:, None]) & (
    f_idx[None] >= last[:, None] - lookback_frames
  )
  lo_x = torch.where(live, win["ox"], -big).flip(1).cummax(1).values.flip(1)
  lo_y = torch.where(live, win["oy"], -big).flip(1).cummax(1).values.flip(1)
  hi_x = torch.where(live, win["ox"], big).flip(1).cummin(1).values.flip(1) + n
  hi_y = torch.where(live, win["oy"], big).flip(1).cummin(1).values.flip(1) + n

  rb, f = hits.robot, hits.frame.clamp(max=win["ox"].shape[1] - 1)
  x, y, z = hits.xyz.unbind(-1)
  keep = live[rb, f] & got[rb, f]
  keep &= (x - win["cx"][rb, f]).abs() < cfg.size / 2
  keep &= (y - win["cy"][rb, f]).abs() < cfg.size / 2
  keep &= (z - win["bz"][rb, f]).abs() < cfg.z_band
  cx = torch.floor(x / cfg.res).long()
  cy = torch.floor(y / cfg.res).long()
  keep &= (
    (cx >= lo_x[rb, f]) & (cx < hi_x[rb, f]) & (cy >= lo_y[rb, f]) & (cy < hi_y[rb, f])
  )
  rb, cx, cy, z, t = rb[keep], cx[keep], cy[keep], z[keep], hits.t[keep]
  cell = (rb * n + (cy - oy_p[rb])) * n + (cx - ox_p[rb])
  size = r_count * n * n
  newest = torch.full((size,), -1e18, device=dev, dtype=torch.float64)
  newest.scatter_reduce_(0, cell, t, "amax")
  fresh = (publish_t[rb] - newest[cell]) <= cfg.max_age
  nb = torch.floor(newest[cell] / cfg.bin_s)
  inwin = torch.floor(t / cfg.bin_s) > nb - cfg.window_bins
  sel = fresh & inwin
  cell, z = cell[sel], z[sel]
  order = torch.argsort(z)
  cell, z = cell[order], z[order]
  order = torch.argsort(cell, stable=True)
  cell, z = cell[order], z[order]
  cnt = torch.bincount(cell, minlength=size)
  first = torch.cumsum(cnt, 0) - cnt
  out = torch.full((size,), float("nan"), device=dev)
  has = cnt > 0
  lo1 = z[first[has]]
  robust = cnt[has] >= cfg.robust_min_count
  lo2 = z[(first[has] + 1).clamp(max=max(z.numel() - 1, 0))]
  out[has] = torch.where(robust, lo2, lo1)
  return out.reshape(r_count, n, n), torch.stack([ox_p, oy_p], -1)


def crop(
  grid: torch.Tensor, origin: torch.Tensor, pos: torch.Tensor, yaw: torch.Tensor,
  cfg: GridCfg, cells: int = 64, res: float = 0.05,
) -> torch.Tensor:  # fmt: skip
  """The impact model's map from a grid: [R, cells, cells] heights relative
  to the base z, yaw frame, trunk-centred, NaN unknown (rows = y)."""
  dev = grid.device
  ax = (torch.arange(cells, device=dev) - (cells - 1) / 2) * res
  yy, xx = torch.meshgrid(ax, ax, indexing="ij")
  c, s = yaw.cos()[:, None, None], yaw.sin()[:, None, None]
  wx = pos[:, 0, None, None] + c * xx - s * yy
  wy = pos[:, 1, None, None] + s * xx + c * yy
  j = torch.floor(wx / cfg.res).long() - origin[:, 0, None, None]
  i = torch.floor(wy / cfg.res).long() - origin[:, 1, None, None]
  n = cfg.n
  ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
  ar = torch.arange(grid.shape[0], device=dev)[:, None, None]
  v = grid[ar, i.clamp(0, n - 1), j.clamp(0, n - 1)]
  return torch.where(ok, v, torch.nan) - pos[:, 2, None, None]
