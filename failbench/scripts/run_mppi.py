"""Run the MPPI planner in closed loop on FailBench trials.

The sim stands in for the robot, and the planner (``failbench/mppi``) only
gets what the Go2 itself would have:

- HIM's velocity estimate and latent, the IMU and the joint encoders;
- an elevation map: in sim a trunk-centred, yaw-aligned ray-cast grid
  (``map_cells`` at 0.05 m), masked by what the head LiDAR saw over the
  last 1.5 s (``failbench.data.build.lidar_known``) and noised as in
  training. On the robot an elevation mapper replaces this. The impact model
  sees the centre 64x64 crop, the footprint sweep all of it
  (``sweep_map="oracle"`` gives the sweep the full clean map instead, for
  debugging);
- a pose estimate (odometry) with random-walk drift (``odom_*_std``), used
  for the goal, the lane and the map fusion;
- the fault, known once it fires (``--no-fault-aware``: never told, for the
  fault-blind comparison).

Each env stands for ``warmup_s`` (the command term's), walks toward its
goal with the data's goal follower until ``start_s`` (the history is then
full), and from there MPPI drives, re-planning every 0.1 s with a one-cycle
delay. A planner command takes effect one control step after it is written
(the command term updates before the observation in
``ManagerBasedRlEnv.step``). An env stops (zero command) once it reaches its
goal or falls: tipped over 60 degrees, or down as the data counts a fall
(``failbench.data.build.FallMonitor``; known 0.5 s after it happens).

Writes ``<output>.npz`` (per-step robot state and per-cycle plans, for
``failbench/scripts/play_mppi.py``) and ``<output>.json`` (per-trial and
per-family results).
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
import tyro
from go2_him.him.env_cfg import LIN_VEL_SCALE
from heat_bench.envs_mjlab.fault_impact import (
  TRUNK_GROUPS,
  body_group,
  body_part,
  fault_elevation_sensor_cfg,
  heading,
  tilt_angle,
)
from heat_bench.envs_mjlab.joint_fault_injection import (
  FAULT_CONTACT_SENSOR,
  contacts_in_base_frame,
)
from heat_bench.scripts.policy_loading import load_runner

from failbench.commands import GOAL_TERM, GoalVelocityCommand
from failbench.data.build import FallMonitor, _yaw_rotate_quat, lidar_known
from failbench.distill.dump import LabelDump
from failbench.distill.layers import SEVERITY_NORM, map_layers
from failbench.distill.relabel import RelabelSet, relabel_values
from failbench.env_cfg import (
  DEFAULT_TASK,
  GOAL_MODES,
  MAP_CELLS,
  MAP_RESOLUTION,
  failbench_env_cfg,
)
from failbench.faults import (
  FAULT_TERM,
  NOMINAL,
  FaultFamily,
  FaultMixture,
  encode_fault,
  faulted_joint,
  inject_kinodynamic_fault,
)
from failbench.global_planner import plan_paths
from failbench.goals import route_progress, sample_goal
from failbench.house import LAYOUTS
from failbench.house_terrain import HOUSE_TERRAINS, HouseTerrainCfg, route_table
from failbench.live_view import LiveView
from failbench.mppi.cbf import (
  CbfCfg,
  CbfFilter,
  fields_of_levels,
  severity_fields,
  severity_levels,
)
from failbench.mppi.costmap import distance_field, drop_cells, obstacle_cells
from failbench.mppi.distilled_critic import DistilledCritic, ImpactContext, load_student
from failbench.mppi.dwb import Dwb, DwbCfg
from failbench.mppi.fault_critic import FaultRiskCritic
from failbench.mppi.inputs import HistoryBuffer, crop_center
from failbench.mppi.models import DynamicsModel, ImpactDynamics, ZeroDriftModel
from failbench.mppi.nav2 import Nav2Mppi, Nav2MppiCfg, nav2_costmap
from failbench.mppi.planner import VULNERABLE_FAULTS, Mppi, MppiCfg
from failbench.mppi.profiles import PROFILES, apply_changes, changes_from_stock
from failbench.mppi.risk_critic import RiskCritic, RiskCriticCfg, blank_obstacles
from failbench.mppi.site_fields import SiteFields, scan_site, site_bounds
from failbench.paths import local_path, resample
from failbench.replay import FaultWindow, ObjectBoxes
from failbench.scripts.generate import policy_estimates
from failbench.sensing import LidarCfg, MapMemory, NoiseCfg, corrupt_map
from failbench.severity import (
  DEFAULT_ENERGY_SCALE,
  DROP_SEVERITY,
  ENERGY_SCALE,
  MASS_KG,
  damage,
  geom_severity,
)
from failbench.sim_state import snapshot
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import RayCastSensor
from mjlab.sensor.raycast_sensor import RayCastData
from mjlab.utils.lab_api.math import wrap_to_pi
from mjlab.utils.torch import configure_torch_backends

MPPI_MAP_SENSOR = "mppi_map"
CLOSE_CALL_M = 0.3
FELL_OFF_M = 0.35
"""On ``cliff``, the trunk this far below its starting height has gone over
the ledge (the corridor is flat; the pit is 0.6 m down)."""
"""A trunk centre this close to an obstacle (about 0.1 m of body clearance
beside the trunk) counts as a close call."""
FAMILIES = {
  "mixture": FaultMixture(),
  "nominal": FaultMixture(probs=(1.0, 0.0, 0.0)),
  "lock": FaultMixture(probs=(0.0, 1.0, 0.0)),
  "weak": FaultMixture(probs=(0.0, 0.0, 1.0)),
  "free": FaultMixture(probs=(0.0, 0.0, 1.0), limp_prob=1.0),
  "priced": FaultMixture(pairs=VULNERABLE_FAULTS, balanced=True),
}
"""Fault mixture per ``--family``; ``free`` is WEAK at zero torque only (a
limp joint, heat_bench's FREE); ``priced`` is one of the fault-risk
planner's default faults (``VULNERABLE_FAULTS``), each as often."""


@dataclass(frozen=True)
class RunMppiConfig:
  checkpoint_file: str
  """The frozen HIM policy."""
  output: str
  """Output path without extension (``.npz`` and ``.json`` are appended, so
  dots in the name are kept)."""
  controller: Literal["mppi", "follower"] = "mppi"
  planner: Literal["legacy", "nav2", "dwb"] = "legacy"
  """``nav2``: Nav2's MPPI (``failbench/mppi/nav2.py``, settings ``nav2``);
  ``dwb``: Nav2's DWB (``failbench/mppi/dwb.py``, settings ``dwb``);
  ``legacy``: FailBench's own MPPI over the impact model (``mppi``)."""
  post_fault: Literal["replan", "hold"] = "replan"
  """After a fault fires: ``hold`` the command running then for
  ``hold_s``, then stop (every planner alike, nothing replanned); ``replan``
  keeps planning, told of the fault (``fault_aware``)."""
  hold_s: float = 2.5
  """``follower``: no planner; the data's goal follower (turn toward the
  goal, walk at the trial's cruise speed) drives from ``start_s``, steering
  on the same odometry. The baseline MPPI has to beat."""
  model: str | None = None
  """Impact model checkpoint (``best.pt``); none = the zero-drift stub."""
  replan_every_s: float = 0.1
  """Replan this often; in between, the robot plays the current plan out
  open loop (goal and fall checks still run every 0.1 s). Longer commitments
  show how good each plan is, since feedback can't fix it as fast."""
  realtime: bool = False
  """Plan as a robot does live (Nav2 / DWB): a plan takes effect only once
  the planner's measured compute time (costmap, critic context and
  ``planner.step``) has passed in sim time, the robot playing its previous
  plan meanwhile, and no new plan starts until it has (a planner slower
  than ``replan_every_s`` skips cycles)."""
  house_route: str | None = None
  """A household layout's one route, ``FROM:TO``, each a place of the layout
  (``failbench/house.py``) or ``x,y`` in metres in its frame; the global
  path is planned between them. Default: the layout's own routes."""
  live: bool = False
  """Show robot 0 in a MuJoCo window paced to the wall clock, with its plan
  and global path."""
  live_brightness: float = 1.0
  live_map: Literal["none", "model", "scan", "student"] = "none"
  """``--live``: ``model`` draws the impact model's elevation map input (the
  3.2 m crop round the robot, objects flattened, as the critic gives it) as
  tiles at their height, coloured by height; ``scan`` draws each cell of
  the planner's scan it counts as something to hit (``severity_levels``),
  coloured by severity; ``student`` draws the distilled critic's map layers
  (``--distilled-critic``): each known cell at its terrain height, those it
  counts as something to hit coloured by severity."""
  decor: bool | None = None
  """Household objects drawn as stylised figures (``failbench/decor.py``),
  look only: the boxes stay and are all that is checked. None: on with
  ``--live``."""
  prebuilt_fields: bool = False
  """The risk critic's distance fields built once from a scan of the whole
  site and cropped at the robot's pose each cycle (``mppi/site_fields.py``),
  not rebuilt from its own scan; drops still per cycle. Static site and
  ``--sweep-map oracle`` only."""
  """``--live``: the light, as a fraction of the environment figure's."""
  fault_aware: bool = True
  """Tell the dynamics model the fault once it fires; off, it is always given
  the healthy vector (a planner that ignores the fault, same model)."""
  task: str = DEFAULT_TASK
  terrain: str = "course"
  terrain_seed: int | None = None
  num_envs: int = 16
  duration_s: float = 30.0
  fault_time_s: tuple[float, float] = (4.0, 8.0)
  """When faults fire (s), without ``fault_place_m``."""
  fault_place_m: tuple[float, float] | None = (1.5, 6.0)
  """Fire each fault at a place on the route: once the robot has got this
  far along it from the spawn (m, ``route_progress``; stratified over the
  robots, the same places for every planner of a seed). Faults are rare
  and come by the metre, so a trial's damage is what a fault at that place
  does, whatever the planner did before: by time, a slower planner would
  meet its fault further back than a faster one, and by distance walked,
  metres wasted in the open would use it up harmlessly. None: by
  ``fault_time_s``."""
  fault_place_frac: tuple[float, float] | None = None
  """Overrides ``fault_place_m`` (house terrains): fire once the robot has
  got this fraction of its route's straight start-to-goal length along it,
  stratified over each route's robots (``i % routes``) and the same for
  every planner of a seed."""
  fault_place_along_path: bool = False
  """With ``fault_place_frac`` on house terrains: measure the fraction and
  the robot's progress along its route's global path instead of the
  straight start-to-goal line (routes that double back, e.g. round an
  island, would otherwise fault only near their start)."""
  fault_window_s: float = 3.0
  """House terrains: safety metrics over this long after each fault (the
  risk critic's horizon; ``failbench.replay.FaultWindow``), in each trial's
  ``window``."""
  fault_timeout_s: float = 20.0
  """With ``fault_place_m``: a robot that hasn't got that far by then faults
  anyway, so hanging back doesn't dodge faults."""
  family: Literal["mixture", "nominal", "lock", "weak", "free", "priced"] = "mixture"
  start_s: float = 2.5
  """MPPI takes over from the goal follower (history and fused poses full)."""
  map_cells: int = 160
  map_log_every: int = 10
  explain: bool = False
  """On the map-log cycles, also log every candidate plan scored with both
  the fault the planner is told and the other choice (healthy vs the true
  fault), and the plan MPPI would pick with each, for
  ``failbench/scripts/explain_mppi.py``."""
  """Log the planning map and its obstacle cells every n cycles (0: never)."""
  """Planning map side (cells, 0.05 m): 8 m, about a 5 s plan at 0.8 m/s."""
  sweep_map: Literal["memory", "lidar", "oracle"] = "memory"
  """The planners' map (costmap and the risk critic's object fields; the
  impact model always gets the 1.5 s LiDAR crop it was trained on):
  ``memory`` keeps what the LiDAR saw in a world grid until it is seen again
  (``MapMemory``, as an elevation mapper or Nav2's obstacle layer), ``lidar``
  only the last 1.5 s (tall objects drop out beside the robot, above the
  head LiDAR's view), ``oracle`` the full clean map."""
  memory_size_m: float = 40.0
  save_state_every_s: float = 0.0
  """Snapshot every env's full state this often (``failbench/sim_state.py``)
  into the log (``snap_*``, with ``snap_step``), so faults can be replayed
  from any moment (``replay_faults.py``); 0: never."""
  odom_xy_std: float = 0.02
  """Odometry position random walk (m per sqrt(s))."""
  odom_yaw_std: float = 0.005
  """Odometry heading random walk (rad per sqrt(s))."""
  arrive_radius: float = 0.5
  waypoint_radius: float = 1.0
  """On waypoint terrains (``l_course``, ``doors``), move on to the next waypoint
  within this distance of the current one (or once past it)."""
  mppi: MppiCfg = field(default_factory=MppiCfg)
  nav2: Nav2MppiCfg = field(default_factory=Nav2MppiCfg)
  nav2_profile: str = "stock"
  """A ``failbench.mppi.profiles.PROFILES`` entry, applied over ``nav2``
  (and over any ``--nav2.*`` flag). The run's JSON lists every parameter
  that differs from stock either way."""
  dwb: DwbCfg = field(default_factory=DwbCfg)
  risk_critic: bool = False
  """``nav2`` / ``dwb``: add the fault-risk critic (``risk``,
  ``failbench/mppi/risk_critic.py``), our method; its ``weight`` the knob."""
  risk: RiskCriticCfg = field(default_factory=RiskCriticCfg)
  distilled_critic: str | None = None
  """With ``risk_critic``: plan with the distilled critic in this
  checkpoint (``failbench/distill``) instead of the impact model's; the
  teacher still logs the chosen plan's throws."""
  distill_dump: str | None = None
  """With ``risk_critic`` on ``nav2``: record the critic's labels for the
  distilled critic (``failbench/distill/dump.py``) into
  ``<this>_<i>.npz``, every ``distill_every`` cycles, robots not yet
  faulted. The critic prices every cycle even at weight 0."""
  distill_every: int = 10
  distill_cheap: bool = False
  """With ``distill_dump``: the critic plans as configured (``risk.top_m``,
  ``risk.clear_m``; not at all at weight 0) and, on the recorded cycles,
  prices in full only the samples the dump keeps, picked from the stock
  cost plus the configured one. The labels are the teacher's; the runs are
  many times cheaper."""
  distill_relabel: float = 0.0
  """Give this share of the objects, per robot, a random severity on the
  planner's map (physics and the safety metrics keep the true class), so
  the distillation data ties no shape, room or class to a severity."""
  distill_relabel_set: RelabelSet = "train"
  """The severities relabelled objects draw from (``relabel_values``):
  ``train``, or ``held_out``, values between them, to check the student on
  severities it never saw."""
  global_route: bool = False
  """``nav2`` / ``dwb``: track a NavFn-style global path (``_global_route``)
  instead of the straight line to the goal, as stock Nav2 runs its local
  planner. Without one a block on the line leaves MPPI's left and right
  samples to average out, straight into it."""
  global_every_s: float = 1.0
  """Replan the global path this often (Nav2's default navigator: 1 Hz)."""
  cbf: CbfCfg = field(default_factory=CbfCfg)
  """A CBF safety filter on MPPI's command (``failbench/mppi/cbf.py``), each
  cycle on the map MPPI plans on; off at ``margin`` 0."""
  lidar: LidarCfg = field(default_factory=LidarCfg)
  noise: NoiseCfg = field(default_factory=NoiseCfg)
  fuse_back_s: tuple[float, ...] = (0.5, 1.0, 1.5)
  history_s: float = 2.0
  lidar_chunk: int = 4
  device: str | None = None
  seed: int = 0


def _touched_worst(
  touch: torch.Tensor,
  contact_w: torch.Tensor,
  rays: RayCastData,
  geom_value: torch.Tensor,
  reach_m: float = 0.08,
) -> torch.Tensor:
  """Worst value per env ``[n]`` of what its touching contacts (``touch [n,
  N]`` at ``contact_w [n, N, 3]``) are on: the largest ``geom_value [n,
  ngeom + 1]`` (a severity or a hit's damage) of the geoms the map's rays
  hit within ``reach_m`` (xy) of each contact."""
  out = torch.zeros(touch.shape[0], device=touch.device)
  ids = rays.hit_geom_id.long()
  sev = geom_value.expand(ids.shape[0], -1).gather(1, ids % geom_value.shape[-1])
  for b in touch.any(-1).nonzero()[:, 0].tolist():
    pts = contact_w[b, touch[b], :2]
    # Not cdist: on GPU it takes |a|^2 + |b|^2 - 2ab by a matmul, which in
    # TF32 (mjlab's default) is metres off at world coordinates of tens of m.
    gap = pts[:, None] - rays.hit_pos_w[b, None, :, :2]
    near = gap.norm(dim=-1) < reach_m  # [M, R]
    out[b] = torch.where(near, sev[b], 0.0).amax()
  return out


def _yaw_quat_mul(quat: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  return _yaw_rotate_quat(quat[:, None], yaw)[:, 0]


def _to_yaw_frame_2d(xy: torch.Tensor, origin: torch.Tensor, yaw: torch.Tensor):
  d = xy - origin
  c, s = torch.cos(yaw), torch.sin(yaw)
  return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1)


def _global_route(
  height: torch.Tensor,
  goal: torch.Tensor,
  pose_w: torch.Tensor,
  pcfg: Nav2MppiCfg | DwbCfg,
  severity: torch.Tensor | None,
  max_m: float = 12.0,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Each robot's global path (``failbench/global_planner.py``, NavFn-style)
  to its ``goal [n, 2]`` (yaw frame) on the costmap of the clean map
  ``height [n, H, W]`` around it, the static map a deployed robot plans on:
  points ``[n, P, 2]`` (world) every ``pcfg.path_resolution`` and how many
  are its own ``[n]``. A goal beyond the map is pulled in to 0.3 m inside
  its edge; where no path is found, the straight line."""
  res = pcfg.path_resolution
  cost = nav2_costmap(height, MAP_RESOLUTION, pcfg.costmap, severity).cpu().numpy()
  edge = (height.shape[-1] - 1) / 2 * MAP_RESOLUTION - 0.3
  scale = (edge / goal.abs().amax(-1).clamp(min=1e-6)).clamp(max=1.0)
  target = (goal * scale[:, None]).cpu().numpy()
  points = round(max_m / res) + 1
  paths, reals = [], []
  for k in range(len(goal)):
    found = plan_paths(cost[k], MAP_RESOLUTION, np.zeros((1, 2)), target[k : k + 1])[0]
    poly = found if found is not None else np.stack([np.zeros(2), target[k]])
    poly_t = torch.as_tensor(poly, dtype=torch.float32, device=goal.device)
    pts, real = resample(poly_t[None], res, points)
    paths.append(pts[0])
    reals.append(real[0])
  path_b = torch.stack(paths)
  return _to_world(path_b, pose_w[:, :2], pose_w[:, 2]), torch.stack(reals)


def _house_routes(
  name: str, origins: torch.Tensor, pcfg: Nav2MppiCfg | DwbCfg
) -> tuple[torch.Tensor, torch.Tensor]:
  """Robot ``i``'s global path on layout ``name``: route ``i % routes``
  (``route_table``), world points ``[n, P, 2]`` every
  ``pcfg.path_resolution`` and how many are its own ``[n]``."""
  _, paths = route_table(name)
  res = pcfg.path_resolution
  longest = max(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in paths)
  vmax = max(len(p) for p in paths)
  polys = torch.stack(
    [
      torch.as_tensor(np.concatenate([p, np.repeat(p[-1:], vmax - len(p), 0)]))
      for p in paths
    ]
  ).to(origins.device)
  pts, real = resample(polys, res, round(longest / res) + 2)
  idx = torch.arange(len(origins), device=origins.device) % len(paths)
  return pts[idx] + origins[:, None, :2], real[idx]


def _to_world(path: torch.Tensor, pos: torch.Tensor, yaw: torch.Tensor):
  """``path [n, T, 3]`` in each robot's yaw frame -> world (x, y)."""
  c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
  x, y = path[..., 0], path[..., 1]
  return torch.stack(
    [pos[:, None, 0] + c * x - s * y, pos[:, None, 1] + s * x + c * y], -1
  )


# --live-map tile colours by severity (the live view's class colours).
_TILE_RGBA = {
  4.0: (0.32, 0.32, 0.31, 0.9),  # Wall.
  8.0: (0.11, 0.69, 0.48, 0.9),  # Box.
  25.0: (0.16, 0.47, 0.84, 0.9),  # Glass.
  50.0: (0.92, 0.41, 0.20, 0.9),  # Person, or a drop.
}


def _scan_tiles(
  height: torch.Tensor,
  severity: torch.Tensor,
  pos: torch.Tensor,
  yaw: torch.Tensor,
  cfg: RunMppiConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
  """Robot 0's scan as tiles for ``LiveView.set_cells``: every cell the
  planner counts as something to hit, at its scanned height (world frame),
  coloured by its severity (the nearest of ``_TILE_RGBA``)."""
  level = severity_levels(height, severity, MAP_RESOLUTION, cfg.mppi.footprint)[0]
  j, i = torch.nonzero(level > 0, as_tuple=True)
  h, w = level.shape
  x = (i.float() - (w - 1) / 2) * MAP_RESOLUTION
  y = (j.float() - (h - 1) / 2) * MAP_RESOLUTION
  c, s = torch.cos(yaw[0]), torch.sin(yaw[0])
  world = torch.stack(
    [
      pos[0, 0] + c * x - s * y,
      pos[0, 1] + s * x + c * y,
      pos[0, 2] + height[0, j, i].nan_to_num(0.0) + 0.01,
    ],
    -1,
  )
  keys = torch.tensor(list(_TILE_RGBA), device=level.device)
  pick = (level[j, i, None] - keys).abs().argmin(-1).cpu().numpy()
  colours = np.array(list(_TILE_RGBA.values()))[pick]
  return world.cpu().numpy(), colours, MAP_RESOLUTION / 2


def _model_tiles(
  model_map: torch.Tensor, pos: torch.Tensor, yaw: torch.Tensor
) -> tuple[np.ndarray, np.ndarray, float]:
  """Robot 0's impact-model map ``[1, 2, H, W]`` (height relative to the
  trunk, known) as tiles for ``LiveView.set_cells``: each known cell at its
  height, blue 0.5 m or more below the robot's floor (the map's median),
  white at it, orange 0.5 m or more above."""
  height, known = model_map[0, 0].float(), model_map[0, 1] > 0.5
  j, i = torch.nonzero(known, as_tuple=True)
  h, w = height.shape
  x = (i.float() - (w - 1) / 2) * MAP_RESOLUTION
  y = (j.float() - (h - 1) / 2) * MAP_RESOLUTION
  z = height[j, i]
  c, s = torch.cos(yaw[0]), torch.sin(yaw[0])
  world = torch.stack(
    [pos[0, 0] + c * x - s * y, pos[0, 1] + s * x + c * y, pos[0, 2] + z + 0.01], -1
  )
  f = ((z - z.median()) / 0.5).clamp(-1, 1).cpu().numpy()[:, None]
  white = np.array([0.95, 0.95, 0.95])
  blue, orange = np.array([0.16, 0.47, 0.84]), np.array([0.92, 0.41, 0.20])
  rgb = np.where(f < 0, white + (blue - white) * -f, white + (orange - white) * f)
  colours = np.concatenate([rgb, np.full((len(rgb), 1), 0.85)], 1)
  return world.cpu().numpy(), colours, MAP_RESOLUTION / 2


def _student_tiles(
  layers: torch.Tensor, pos: torch.Tensor, yaw: torch.Tensor, floor: float
) -> tuple[np.ndarray, np.ndarray, float]:
  """Robot 0's distilled-critic map ``[1, NUM_LAYERS, H, W]`` (``map_layers``)
  as tiles for ``LiveView.set_cells``: each known cell at its terrain height
  over the floor (``floor`` m from the trunk), a hit cell coloured by its
  severity (the nearest of ``_TILE_RGBA``), the rest blue 0.5 m or more
  below the floor, white at it, orange 0.5 m or more above."""
  terrain, known, hit, sev = layers[0].float()
  j, i = torch.nonzero(known > 0.5, as_tuple=True)
  h, w = terrain.shape
  x = (i.float() - (w - 1) / 2) * MAP_RESOLUTION
  y = (j.float() - (h - 1) / 2) * MAP_RESOLUTION
  z = terrain[j, i]
  c, s = torch.cos(yaw[0]), torch.sin(yaw[0])
  world = torch.stack(
    [
      pos[0, 0] + c * x - s * y,
      pos[0, 1] + s * x + c * y,
      pos[0, 2] + floor + z + 0.01,
    ],
    -1,
  )
  f = (z / 0.5).clamp(-1, 1).cpu().numpy()[:, None]
  white = np.array([0.95, 0.95, 0.95])
  blue, orange = np.array([0.16, 0.47, 0.84]), np.array([0.92, 0.41, 0.20])
  rgb = np.where(f < 0, white + (blue - white) * -f, white + (orange - white) * f)
  colours = np.concatenate([rgb, np.full((len(rgb), 1), 0.6)], 1)
  is_hit = (hit[j, i] > 0.5).cpu().numpy()
  keys = torch.tensor(list(_TILE_RGBA), device=layers.device)
  pick = (sev[j, i, None] * SEVERITY_NORM - keys).abs().argmin(-1).cpu().numpy()
  colours[is_hit] = np.array(list(_TILE_RGBA.values()))[pick[is_hit]]
  return world.cpu().numpy(), colours, MAP_RESOLUTION / 2


def _set_house_route(terrain: str, spec: str) -> None:
  """Give household layout ``terrain`` the one route ``spec`` (``FROM:TO``)."""
  if terrain not in HOUSE_TERRAINS:
    raise ValueError("--house-route is for the household layouts (house_*).")
  name = HOUSE_TERRAINS[terrain]
  lay = LAYOUTS[name]
  places = dict(lay.places)
  ends = spec.split(":")
  if len(ends) != 2:
    raise ValueError(f"--house-route wants FROM:TO, got {spec!r}.")
  for end in ends:
    if end in places:
      continue
    try:
      x, y = (float(v) for v in end.split(","))
    except ValueError:
      known = ", ".join(sorted(places))
      raise ValueError(f"{end!r}: not x,y nor a place of {name} ({known}).") from None
    places[end] = (x, y)
  LAYOUTS[name] = replace(lay, places=places, routes=((ends[0], ends[1]),))
  route_table.cache_clear()


def run(cfg: RunMppiConfig) -> dict:
  cfg = replace(cfg, nav2=apply_changes(cfg.nav2, PROFILES[cfg.nav2_profile]))
  if cfg.house_route:
    _set_house_route(cfg.terrain, cfg.house_route)
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(cfg.seed)
  mixture = FAMILIES[cfg.family]
  env_cfg = failbench_env_cfg(
    cfg.task,
    cfg.terrain,
    cfg.terrain_seed,
    fault_time_s=(
      cfg.fault_time_s
      if cfg.fault_place_m is None and cfg.fault_place_frac is None
      else (cfg.fault_timeout_s, cfg.fault_timeout_s)
    ),
    mixture=mixture,
  )
  env_cfg.scene.num_envs = cfg.num_envs
  if cfg.live if cfg.decor is None else cfg.decor:
    assert env_cfg.scene.terrain is not None
    gen = env_cfg.scene.terrain.terrain_generator
    house = gen.sub_terrains.get("house") if gen is not None else None
    if isinstance(house, HouseTerrainCfg):
      house.decor = True
  if (cfg.map_cells - MAP_CELLS) % 2:
    raise ValueError("map_cells - 64 must be even to share the model's grid.")
  side = (cfg.map_cells - 1) * MAP_RESOLUTION
  big = fault_elevation_sensor_cfg(size=(side, side), resolution=MAP_RESOLUTION)
  big.name = MPPI_MAP_SENSOR
  env_cfg.scene.sensors = (env_cfg.scene.sensors or ()) + (big,)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped, runner = load_runner(
    env, device, checkpoint_file=cfg.checkpoint_file, task_id=cfg.task
  )
  policy = runner.get_inference_policy(device=device)
  actor = runner.alg.get_policy()
  model: DynamicsModel = (
    ImpactDynamics.from_checkpoint(cfg.model, device) if cfg.model else ZeroDriftModel()
  )
  print(f"[INFO] Dynamics: {cfg.model or 'zero-drift stub'} (map: {model.map_mode})")

  n, step_dt = env.num_envs, env.step_dt
  robot = env.scene["robot"]
  fault = env.event_manager.get_term_cfg(FAULT_TERM).func
  assert isinstance(fault, inject_kinodynamic_fault)
  command = env.command_manager.get_term("twist")
  goal_term = env.event_manager.get_term_cfg(GOAL_TERM).func
  # Fault places, stratified over the robots, from their own generator so
  # every planner run with this seed meets its faults at the same places.
  place = torch.full((n,), float("inf"), device=device)
  if cfg.fault_place_m is not None:
    gen = torch.Generator().manual_seed(cfg.seed)
    lo, hi = cfg.fault_place_m
    u = (torch.randperm(n, generator=gen) + torch.rand(n, generator=gen)) / n
    place = (lo + (hi - lo) * u).to(device)
  frac = None
  if cfg.fault_place_frac is not None:
    if cfg.terrain not in HOUSE_TERRAINS:
      raise ValueError("fault_place_frac is for house terrains.")
    gen = torch.Generator().manual_seed(cfg.seed)
    routes = len(route_table(HOUSE_TERRAINS[cfg.terrain])[1])
    group = torch.arange(n) % routes
    u = torch.empty(n)
    for r in range(routes):
      rows = (group == r).nonzero()[:, 0]
      k = len(rows)
      u[rows] = (torch.randperm(k, generator=gen) + torch.rand(k, generator=gen)) / k
    lo, hi = cfg.fault_place_frac
    frac = (lo + (hi - lo) * u).to(device)
  placed = cfg.fault_place_m is not None or frac is not None
  spawn_xy = torch.zeros(n, 2, device=device)
  assert isinstance(goal_term, sample_goal)
  assert isinstance(command, GoalVelocityCommand)
  elev = env.scene[MPPI_MAP_SENSOR]
  geom_sev = geom_severity(env.sim.mj_model, device=device)
  map_sev = geom_sev.expand(n, -1).clone()
  """Severity per env and geom on the planner's map (``distill_relabel``)."""
  if cfg.distill_relabel > 0:
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    levels = torch.tensor(
      relabel_values(cfg.distill_relabel_set), device=device, dtype=map_sev.dtype
    )
    draw = levels[
      torch.randint(len(levels), map_sev.shape, generator=gen, device=device)
    ]
    swap = (geom_sev > 0) & (
      torch.rand(map_sev.shape, generator=gen, device=device) < cfg.distill_relabel
    )
    map_sev = torch.where(swap, draw, map_sev)
  geom_scale = geom_severity(
    env.sim.mj_model, ENERGY_SCALE, DEFAULT_ENERGY_SCALE, device, ground=1.0
  )
  assert isinstance(elev, RayCastSensor)
  sensor = env.scene[FAULT_CONTACT_SENSOR]
  cells = cfg.map_cells
  mid = slice(cells // 2 - 2, cells // 2 + 2)
  geom_part = [body_group(body_part(g)) for g in sensor.primary_names]
  slot_trunk = torch.tensor(
    [g in TRUNK_GROUPS for g in geom_part], device=device
  ).repeat_interleave(sensor.cfg.num_slots)
  slot_body = torch.tensor(
    [g != "foot" for g in geom_part], device=device
  ).repeat_interleave(sensor.cfg.num_slots)

  planner: Mppi | Nav2Mppi | Dwb
  risk_critic: RiskCritic | None = None
  route_w: torch.Tensor | None = None
  route_real = route_at = torch.zeros(n, dtype=torch.long, device=device)
  route_t = -math.inf
  if cfg.realtime and cfg.planner not in ("nav2", "dwb"):
    raise ValueError("--realtime is for --planner nav2 / dwb.")
  if cfg.prebuilt_fields and not (cfg.risk_critic and cfg.sweep_map == "oracle"):
    raise ValueError("--prebuilt-fields needs --risk-critic and --sweep-map oracle.")
  if cfg.planner in ("nav2", "dwb"):
    if cfg.explain or cfg.replan_every_s != cfg.nav2.model_dt:
      raise ValueError("Nav2 MPPI plans every model_dt and has no explain mode.")
    # Our method: the fault risk, priced by the legacy planner's code, as one
    # more critic (``--mppi.fault-risk.p`` > 0; its weight the critic's).
    critics: list = []
    if (cfg.distilled_critic or cfg.distill_dump) and not cfg.risk_critic:
      raise ValueError("The distilled critic and its dump need --risk-critic.")
    if cfg.live_map == "student" and not cfg.distilled_critic:
      raise ValueError("--live-map student draws the --distilled-critic's map.")
    if cfg.risk_critic:
      risk_critic = RiskCritic(cfg.risk, model)
      if cfg.distilled_critic:
        if not isinstance(model, ImpactDynamics):
          raise ValueError("The distilled critic needs the impact model's encoder.")
        student = load_student(cfg.distilled_critic, device)
        critics.append(DistilledCritic(cfg.risk, student, ImpactContext(model)))
      # At 0 it only logs the throws (stock MPPI), unless it labels.
      elif cfg.risk.weight > 0 or cfg.distill_dump:
        critics.append(risk_critic)
    elif cfg.mppi.fault_risk.p > 0:
      engine = Mppi(cfg.mppi, model, n, device)
      critics.append(FaultRiskCritic(engine, cfg.mppi.weights.fault_risk))
    if cfg.planner == "dwb":
      planner = Dwb(cfg.dwb, n, device, extra_critics=critics)
    else:
      planner = Nav2Mppi(cfg.nav2, n, device, extra_critics=critics)
  else:
    planner = Mppi(cfg.mppi, model, n, device)
  dump = None
  if cfg.distill_dump:
    if not isinstance(planner, Nav2Mppi):
      raise ValueError("The distillation labels are recorded on nav2.")
    if cfg.risk.top_m is not None and not cfg.distill_cheap:
      raise ValueError("The labels need every sample priced (no top_m).")
    dump = LabelDump(cfg.distill_dump, seed=cfg.seed)
    if cfg.distill_cheap and risk_critic is not None:
      risk_critic.label_pick = dump.pick
  elif cfg.distill_cheap:
    raise ValueError("--distill-cheap is for --distill-dump.")
  house = HOUSE_TERRAINS.get(cfg.terrain)
  if house is not None:
    # The household layouts: each robot tracks its route's global path,
    # planned once on the layout's map (``failbench/house_terrain.py``).
    if not isinstance(planner, (Nav2Mppi, Dwb)) or cfg.global_route:
      raise ValueError("House terrains run nav2 or dwb on their own routes.")
    route_w, route_real = _house_routes(house, env.scene.env_origins, planner.cfg)
  fault_path = (
    route_w.clone()
    if cfg.fault_place_along_path and route_w is not None and frac is not None
    else None
  )
  window = (
    None
    if house is None
    else FaultWindow(
      ObjectBoxes.from_layout(LAYOUTS[house], device),
      cfg.fault_window_s,
      n,
      device,
      step_s=step_dt,
    )
  )
  frozen = torch.zeros(n, 3, device=device)
  """Each robot's command when its fault fired (``post_fault`` hold)."""
  was_faulted = torch.zeros(n, dtype=torch.bool, device=device)
  shield = None
  if cfg.cbf.margin > 0:
    if cfg.replan_every_s > cfg.mppi.sampler.step_s:
      raise ValueError("The CBF filters each cycle's command on a fresh map.")
    shield = CbfFilter(
      replace(cfg.cbf, footprint=cfg.mppi.footprint, dt=cfg.mppi.sampler.step_s)
    )
  r = planner.substeps
  # What a history step holds is the model's: state and command, then HIM's
  # latent for models trained with it.
  hist_dim = model.model.cfg.history_dim if isinstance(model, ImpactDynamics) else 36
  hist = HistoryBuffer(
    n, round(cfg.history_s / cfg.mppi.sampler.step_s), hist_dim, device
  )
  back = [round(b / step_dt) for b in cfg.fuse_back_s]
  ring_len = max(back) + 1
  ring_pos = torch.zeros(n, ring_len, 3, device=device)
  memory = MapMemory(n, cfg.memory_size_m, MAP_RESOLUTION, device)
  ring_quat = torch.zeros(n, ring_len, 4, device=device)
  odom_xy = torch.zeros(n, 2, device=device)
  odom_yaw = torch.zeros(n, device=device)
  nominal = torch.tensor(NOMINAL, device=device).expand(n, len(fault.joint_names), 2)
  lane = GOAL_MODES[cfg.terrain] == "lane"

  num_steps = round(cfg.duration_s / step_dt)
  num_cycles = num_steps // r + 1
  T = cfg.mppi.sampler.steps
  log: dict[str, np.ndarray] = {
    k: np.zeros((n, num_steps, *shape), np.float32)
    for k, shape in {
      "base_pos_w": (3,),
      "base_quat_w": (4,),
      "joint_pos": (len(fault.joint_names),),
      "cmd": (3,),
      "lin_vel_b": (3,),
      "ang_vel_b": (3,),
      "tilt": (),
      "base_height": (),
    }.items()
  }
  log["trunk_contact"] = np.zeros((n, num_steps), bool)
  log["faulted"] = np.zeros((n, num_steps), bool)
  cyc: dict[str, np.ndarray] = {
    k: np.full((n, num_cycles, *shape), np.nan, np.float32)
    for k, shape in {
      "path_w": (T, 2),
      "pred_w": (T, 2),
      "pred_std": (T, 3),
      "pred_yaw_w": (T,),
      "pred_p_fallen": (T,),
      "pred_p_collision": (T,),
      "p_fall_soon": (),
      "drift_end": (3,),
      "origin_w": (4,),
      "p_fallen": (),
      "ess": (),
      "true_pred_w": (T, 2),
      "true_pred_std": (T, 3),
      "true_p_fallen": (),
    }.items()
  }
  # The chosen plan's predicted body-contact maps (per second, on the
  # model's 64x64 grid around the trunk at the cycle) as uint8 probability,
  # and that grid's clean terrain height, to draw them on.
  num_secs = round(T * cfg.mppi.sampler.step_s)
  contact = np.zeros((n, num_cycles, num_secs, MAP_CELLS, MAP_CELLS), np.uint8)
  contact_height = np.full((n, num_cycles, MAP_CELLS, MAP_CELLS), np.nan, np.float16)
  cyc["step"] = np.full(num_cycles, -1, np.int64)
  every = cfg.map_log_every
  num_maps = num_cycles // every + 1 if every else 0
  maps = np.full((n, num_maps, cells, cells), np.nan, np.float16)
  obstacles = np.zeros((n, num_maps, cells, cells), bool)
  map_severity = np.zeros((n, num_maps, cells, cells), np.uint8)
  risk_log: dict[str, np.ndarray] = {}
  risk_names: list[str] = planner.branch_names()
  """The faults ``risk_log``'s branches are, for the replay."""
  ex: dict[str, np.ndarray] = {}
  if cfg.explain:
    K, sub = cfg.mppi.sampler.num_plans, T // 5
    shapes = {
      "path": ((K, sub, 2), np.float16),
      "pose": ((K, sub, 2), np.float16),
      "alt_pose": ((K, sub, 2), np.float16),
      "cost": ((K,), np.float32),
      "alt_cost": ((K,), np.float32),
      "weight": ((K,), np.float32),
      "alt_weight": ((K,), np.float32),
      "plan_path": ((T, 2), np.float32),
      "plan_pred": ((T, 2), np.float32),
      "plan_pred_alt": ((T, 2), np.float32),
      "alt_plan_path": ((T, 2), np.float32),
      "alt_plan_pred": ((T, 2), np.float32),
      "alt_plan_pred_here": ((T, 2), np.float32),
      "goal": ((2,), np.float32),
    }
    ex = {k: np.full((n, num_maps, *sh), np.nan, dt) for k, (sh, dt) in shapes.items()}
  cost_logs: dict[str, np.ndarray] = {}
  clearance = np.full((n, num_cycles), np.nan, np.float32)
  replan_k = max(1, round(cfg.replan_every_s / cfg.mppi.sampler.step_s))

  active = torch.zeros(n, dtype=torch.bool, device=device)
  reached = torch.zeros(n, dtype=torch.bool, device=device)
  down = torch.zeros(n, dtype=torch.bool, device=device)
  fall = FallMonitor(n, round(0.5 / step_dt), device)
  t_reach = torch.full((n,), float("nan"), device=device)
  collided = torch.zeros(n, dtype=torch.bool, device=device)
  fell_off = torch.zeros(n, dtype=torch.bool, device=device)
  incident = torch.zeros(n, device=device)
  """Worst severity a non-foot body part has touched (or a drop's, gone
  over one) from MPPI's start until arrival."""
  hurt = torch.zeros(n, device=device)
  """Worst damage done (``failbench.severity.damage``: the severity of what
  was touched at the trunk's planar kinetic energy then; a drop's whole
  severity), as the risk critic prices it."""
  start_z = torch.full((n,), float("nan"), device=device)
  plan_time = []
  plan_full: list[bool] = []  # Whether each cycle priced every sample.

  snap_every = round(cfg.save_state_every_s / step_dt) if cfg.save_state_every_s else 0
  snaps: list[dict[str, np.ndarray]] = []
  snap_steps: list[int] = []
  # --realtime: the plan being computed, the control step it lands at and
  # the plan index running then; each plan's compute time (ms).
  rt_new: torch.Tensor | None = None
  rt_land, rt_j0 = 0, 0
  rt_ms: list[float] = []
  rt_at: list[float] = []  # Sim time (s) each plan started.
  live = (
    LiveView(env.sim.mj_model, brightness=cfg.live_brightness) if cfg.live else None
  )
  live_new: np.ndarray | None = None
  live_t0: list[float] = []
  obs, _ = wrapped.reset()
  site: SiteFields | None = None
  critic_inputs: dict | None = None
  if cfg.prebuilt_fields:
    t_site = time.perf_counter()
    mjm = env.sim.mj_model
    if mjm.nmocap:
      raise ValueError("--prebuilt-fields needs a static site (this one has mocap).")
    fp = cfg.risk.footprint
    # From the scanner's height above the trunk (fault_elevation_sensor_cfg).
    z0 = float(robot.data.root_link_pos_w[:, 2].max()) + 2.0
    scan = scan_site(mjm, site_bounds(mjm, fp.max_dist_m), MAP_RESOLUTION, z0)
    site = SiteFields(scan, map_sev, MAP_RESOLUTION, fp)
    print(
      f"[INFO] Site fields: {tuple(scan.height.shape)} cells, levels "
      f"{site.values}, built in {time.perf_counter() - t_site:.1f} s"
    )
  for i in range(num_steps):
    if live is not None and not live.running():
      break
    if rt_new is not None and i >= rt_land:
      # The plan computed rt_land steps ago is ready: run it from where it
      # has got to by now.
      planner.plan = torch.cat(
        [rt_new[:, rt_j0:], rt_new[:, -1:].expand(-1, rt_j0, -1)], 1
      )
      command.external[:] = torch.where(active[:, None], planner.plan[:, 0], 0.0)
      rt_new = None
      if live is not None:
        live.set_path("plan", live_new, (0.1, 0.9, 0.2, 1.0))
        live.set_path("computing", None, None)
    if cfg.post_fault == "hold":
      # The robot hasn't noticed: the command running when the fault fired,
      # held for hold_s, then a stop. Nothing is replanned.
      # Only a fault that changes a joint (a fault-free trial still fires
      # its nominal placeholder).
      new = fault.faulted & ~was_faulted & (faulted_joint(fault.params) >= 0)
      frozen[new] = command.command[new]
      was_faulted |= new
      since = i * step_dt - fault.fault_step.float() * step_dt
      held = torch.where((since < cfg.hold_s)[:, None], frozen, 0.0)
      command.external[:] = torch.where(was_faulted[:, None], held, command.external)
    with torch.no_grad():
      obs, _, _, _ = wrapped.step(policy(obs))
      vel_est, latent = policy_estimates(actor, obs, n, device)
    step = i + 1
    t = step * step_dt
    if live is not None:
      live.update(env.sim.data, t, every=2, step=step)
    if snap_every and step % snap_every == 0:
      snaps.append(snapshot(env, dict(obs)))
      snap_steps.append(step)
    data = robot.data
    pos, quat = data.root_link_pos_w, data.root_link_quat_w

    odom_xy += torch.randn_like(odom_xy) * cfg.odom_xy_std * math.sqrt(step_dt)
    odom_yaw += torch.randn_like(odom_yaw) * cfg.odom_yaw_std * math.sqrt(step_dt)
    est_pos = pos + torch.cat([odom_xy, torch.zeros_like(odom_yaw)[:, None]], -1)
    est_quat = _yaw_quat_mul(quat, odom_yaw)
    ring_pos = torch.cat([ring_pos[:, 1:], est_pos[:, None]], 1)
    ring_quat = torch.cat([ring_quat[:, 1:], est_quat[:, None]], 1)

    z = elev.data.hit_pos_w[..., 2] - pos[:, 2:3]
    height = torch.where(elev.data.distances < 0, float("nan"), z).view(n, cells, cells)
    hit = elev.data.hit_geom_id.long().view(n, -1) % len(geom_sev)  # -1: miss.
    severity = map_sev.gather(1, hit).view(n, cells, cells)
    base_height = -height[:, mid, mid].flatten(1).nanmedian(dim=-1).values
    tilt = tilt_angle(data.projected_gravity_b)
    _, _, contact_w, force_w, valid = contacts_in_base_frame(sensor, robot)
    trunk_hit = (valid & slot_trunk & (force_w.norm(dim=-1) >= 1.0)).any(-1)
    started = t >= cfg.start_s
    down |= fall.update(tilt, base_height, trunk_hit) & started
    collided |= trunk_hit & started & ~reached
    if i == 0:
      start_z = pos[:, 2].clone()
      spawn_xy = pos[:, :2].clone()
      if frac is not None and fault_path is not None:
        span = fault_path.diff(dim=1).norm(dim=-1).sum(-1)
        place = frac * span
      elif frac is not None:
        span = (goal_term.waypoints[:, -1, :2] - spawn_xy).norm(dim=-1)
        place = frac * span
    if placed and fault_path is not None:
      got = route_progress(pos[:, :2], fault_path[:, 0], fault_path[:, 1:])
      fault.fire_now((got >= place) & started)
    elif placed:
      got = route_progress(pos[:, :2], spawn_xy, goal_term.waypoints[..., :2])
      fault.fire_now((got >= place) & started)
    if cfg.terrain == "cliff":
      fell_off |= (pos[:, 2] < start_z - FELL_OFF_M) & started & ~reached
      down |= fell_off
      incident = torch.where(fell_off, incident.clamp(min=DROP_SEVERITY), incident)
      hurt = torch.where(fell_off, hurt.clamp(min=DROP_SEVERITY), hurt)
    touch = (
      valid & slot_body & (force_w.norm(dim=-1) >= 1.0) & (started & ~reached)[:, None]
    )
    if touch.any():
      incident = torch.maximum(
        incident, _touched_worst(touch, contact_w, elev.data, geom_sev[None])
      )
      energy = 0.5 * MASS_KG * data.root_link_lin_vel_w[:, :2].square().sum(-1)
      hit = damage(geom_sev[None], energy[:, None], geom_scale[None])
      hurt = torch.maximum(hurt, _touched_worst(touch, contact_w, elev.data, hit))
    if window is not None:
      real = fault.faulted & (faulted_joint(fault.params) >= 0)
      since = torch.where(
        real, (step - fault.fault_step).float() * step_dt, float("nan")
      )
      org = env.scene.env_origins[:, None, :3]
      fnorm = force_w.norm(dim=-1)
      window.update(
        since,
        data.body_link_pos_w - org,
        contact_w - org,
        valid & (fnorm >= 1.0),  # Feet too: the boxes tell floor from object.
        fnorm,
        data.root_link_lin_vel_w[:, :2].square().sum(-1),
        down,
      )

    state = torch.cat(
      [
        vel_est / LIN_VEL_SCALE,
        data.root_link_ang_vel_b,
        data.projected_gravity_b,
        data.joint_pos,
        data.joint_vel,
      ],
      dim=-1,
    )
    for k, v in {
      "base_pos_w": pos,
      "base_quat_w": quat,
      "joint_pos": data.joint_pos,
      "cmd": command.command,
      "lin_vel_b": data.root_link_lin_vel_b,
      "ang_vel_b": data.root_link_ang_vel_b,
      "tilt": tilt,
      "base_height": base_height,
      "trunk_contact": trunk_hit,
      "faulted": fault.faulted,
    }.items():
      log[k][:, i] = v.detach().cpu().numpy()

    if step % r:
      continue
    hist.push(torch.cat([state, command.command, latent], dim=-1)[:, :hist_dim])
    if t < cfg.start_s:
      continue

    est_yaw = heading(est_quat)
    goal_term.advance(est_pos[:, :2], cfg.waypoint_radius)
    goal = _to_yaw_frame_2d(command.goal_w[:, :2], est_pos[:, :2], est_yaw)
    near = goal_term.final & (goal.norm(dim=-1) < cfg.arrive_radius)
    newly = (~reached & near).nonzero()[:, 0]
    reached[newly] = True
    t_reach[newly] = t
    stopped = reached | down
    fresh = ~active & ~stopped
    if fresh.any():
      planner.reset(fresh.nonzero()[:, 0], command.command[fresh])
    active = ~stopped

    c = step // r
    cyc["step"][c] = i
    # Trunk-to-obstacle distance on the clean map (an evaluation metric only).
    clear_d = distance_field(
      obstacle_cells(height, cfg.mppi.footprint.wall_jump_m), MAP_RESOLUTION, 3.0
    )
    centre = slice(cells // 2 - 1, cells // 2 + 1)
    clear_now = clear_d[:, centre, centre].amin((-1, -2))
    clearance[:, c] = np.where(active.cpu().numpy(), clear_now.cpu().numpy(), np.nan)
    if cfg.controller == "follower":
      gc = command.goal_cfg
      err = wrap_to_pi(torch.atan2(goal[:, 1], goal[:, 0]))
      follow = torch.stack(
        [
          command.speed * torch.cos(err).clamp(min=0.0),
          torch.zeros_like(err),
          (gc.heading_gain * err).clamp(-gc.max_turn, gc.max_turn),
        ],
        dim=-1,
      )
      command.external[:] = torch.where(active[:, None], follow, 0.0)
      command.use_external |= started
      continue
    busy = rt_new is not None and not fresh.any()
    if busy or not (fresh.any() or c % replan_k == 0):
      cmd = torch.where(active[:, None], planner.advance(), 0.0)
      command.external[:] = cmd
      # The committed plan stays where it was drawn in the world.
      off = ~active.cpu().numpy()
      for k, arr in [*cyc.items(), *cost_logs.items()]:
        if k != "step":
          arr[:, c] = arr[:, c - 1]
          arr[off, c] = np.nan
      contact[:, c] = contact[:, c - 1]
      contact_height[:, c] = contact_height[:, c - 1]
      continue

    t0 = time.perf_counter()
    poses = [ring_len - 1] + [ring_len - 1 - b for b in back]
    single, fused = lidar_known(
      height,
      ring_pos[:, poses],
      ring_quat[:, poses],
      MAP_RESOLUTION,
      cfg.lidar,
      cfg.lidar_chunk,
    )
    noisy = corrupt_map(height, fused, cfg.noise)  # [n, 2, H, W]
    if model.map_mode == "clean":
      crop = crop_center(height, MAP_CELLS)
      model_map = torch.stack([torch.nan_to_num(crop), (~crop.isnan()).float()], 1)
    elif model.map_mode == "single":
      model_map = crop_center(corrupt_map(height, single, cfg.noise), MAP_CELLS)
    else:
      model_map = crop_center(noisy, MAP_CELLS)
    if cfg.sweep_map == "oracle":
      plan_h, plan_known = height, ~height.isnan()
    else:
      plan_known = noisy[:, 1] > 0.5
      plan_h = torch.where(plan_known, noisy[:, 0], float("nan"))
      if cfg.sweep_map == "memory":
        plan_h, plan_known = memory.update(
          plan_h, plan_known, est_pos[:, :2], heading(est_quat), est_pos[:, 2]
        )
    told = fault.faulted if cfg.fault_aware else torch.zeros_like(fault.faulted)
    params = torch.where(told[:, None, None], fault.params, nominal)
    inputs = {
      "state": state,
      "him_latent": latent,
      "history": hist.data,
      "fault": encode_fault(params),
      "map": model_map,
    }
    bearing = wrap_to_pi(-est_yaw) if lane else None
    explain_now = cfg.explain and every and (step // r) % every == 0
    alt_inputs = None
    if explain_now:
      alt_told = torch.zeros_like(fault.faulted) if cfg.fault_aware else fault.faulted
      alt_params = torch.where(alt_told[:, None, None], fault.params, nominal)
      alt_inputs = inputs | {"fault": encode_fault(alt_params)}
    route = None
    context: dict | None = None
    if goal_term.waypoints.shape[1] > 1:
      # The waypoint after the current one (itself at the last), so plans
      # are scored on the remaining route, corner then goal.
      nxt = (goal_term.index + 1).clamp(max=goal_term.waypoints.shape[1] - 1)
      route_w = goal_term.waypoints[torch.arange(n, device=device), nxt, :2]
      route = _to_yaw_frame_2d(route_w, est_pos[:, :2], est_yaw)
    planner.track(est_pos[:, :2], replan_k * cfg.mppi.sampler.step_s)
    if isinstance(planner, (Nav2Mppi, Dwb)):
      body_v = torch.cat(
        [(vel_est / LIN_VEL_SCALE)[:, :2], data.root_link_ang_vel_b[:, 2:3]], -1
      )
      rt_t0, rt_held, rt_cur = 0.0, None, None
      if cfg.realtime:
        torch.cuda.synchronize()
        rt_t0 = time.perf_counter()
        # What the robot runs while this plan is computed: the last plan on.
        rt_held = planner.advance()
        rt_cur = planner.plan.clone()
      costmap = nav2_costmap(plan_h, MAP_RESOLUTION, planner.cfg.costmap, severity)
      context = None
      critic_inputs = None
      if cfg.risk_critic:
        # The model knows terrain only: objects are flattened out of its
        # map, and priced by the critic from the severity map.
        objects = crop_center(severity > 0, MAP_CELLS)
        critic_inputs = inputs | {"map": blank_obstacles(model_map, objects)}
        fp = cfg.risk.footprint
        if site is not None:
          risk_fields = site.sample(pos[:, :2], heading(quat), plan_h.shape[-1])
          drops = drop_cells(plan_h, fp, MAP_RESOLUTION)
          if drops.any():  # From the floor the robot is on: per cycle.
            risk_fields.append(
              (DROP_SEVERITY, distance_field(drops, MAP_RESOLUTION, fp.max_dist_m))
            )
          level = None
        else:
          level = severity_levels(plan_h, severity, MAP_RESOLUTION, fp)
          risk_fields = fields_of_levels(level, MAP_RESOLUTION, fp)
        context = {
          "inputs": critic_inputs,
          "risk_fields": risk_fields,
          "exposed": ~told,  # Faults still to come.
        }
        if cfg.distilled_critic:
          context["distill_layers"] = map_layers(
            plan_h, severity, MAP_RESOLUTION, cfg.risk.footprint, level
          )
      elif planner.extra_critics:
        fp = cfg.mppi.footprint
        engine = planner.extra_critics[0].engine
        context = {
          "inputs": inputs,
          "risk_fields": engine._risk_fields(
            obstacle_cells(plan_h, fp.wall_jump_m),
            drop_cells(plan_h, fp, MAP_RESOLUTION),
            severity,
            MAP_RESOLUTION,
          ),
          "exposed": ~told,  # Faults still to come.
        }
      path = None
      if house is not None:
        assert route_w is not None
        pose_w = torch.cat([est_pos[:, :2], est_yaw[:, None]], -1)
        path, route_at = local_path(route_w, route_real, route_at, pose_w, planner.cfg)
      elif cfg.global_route:
        pose_w = torch.cat([est_pos[:, :2], est_yaw[:, None]], -1)
        if route_w is None or fresh.any() or t - route_t >= cfg.global_every_s - 1e-6:
          route_w, route_real = _global_route(
            height, goal, pose_w, planner.cfg, severity
          )
          route_at = torch.zeros_like(route_real)
          route_t = t
        path, route_at = local_path(route_w, route_real, route_at, pose_w, planner.cfg)
      if dump is not None and risk_critic is not None and cfg.distill_cheap:
        if c % cfg.distill_every == 0:
          risk_critic.mode = "label"
        else:
          risk_critic.mode = "off" if cfg.risk.weight == 0 else "cfg"
      out = planner.step(costmap, MAP_RESOLUTION, goal, body_v, context, path)
      if cfg.realtime:
        assert rt_held is not None and rt_cur is not None
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - rt_t0)
        rt_ms.append(ms)
        rt_at.append(i * step_dt)
        lag = max(1, math.ceil(ms / 1e3 / step_dt - 1e-9))  # Control steps.
        rt_new = planner.plan
        # Started at step i, ready by the start of step i + lag.
        rt_land = i + lag
        rt_j0 = int(lag * step_dt / cfg.nav2.model_dt + 1e-9)
        if fresh.any():  # Nothing to run before the first plan.
          rt_land, rt_j0 = i + 1, 0
        planner.plan = rt_cur
        out["cmd"] = rt_held if not fresh.any() else rt_new[:, 0]
      if dump is not None and c % cfg.distill_every == 0:
        assert risk_critic is not None and critic_inputs is not None
        if not risk_critic.last.get("full"):
          raise RuntimeError("A recorded cycle must price every sample.")
        dump.record(
          risk_critic.last,
          -out["weight"],
          critic_inputs,
          plan_h,
          severity,
          active & ~told,
          {"step": np.full(n, step), "env": np.arange(n)},
        )
      if risk_critic is not None and context is not None:
        # Where each imagined fault would throw the plan the robot runs, as
        # the critic prices it (one firing point: now), for the replay.
        shown = risk_critic.throws(
          out["plan"][:, : cfg.nav2.time_steps],
          context | {"resolution": MAP_RESOLUTION},
        )
        out |= {
          "risk_branch": shown["cost"],
          "risk_thrown": shown["pose"][:, None],
          "risk_thrown_std": shown["std"][:, None],
          "risk_p_fall": torch.zeros_like(shown["std"][:, None, ..., 0]),
          "risk_damage": shown["damage"],
          "risk_touch": shown["touch"],
        }
        risk_names = shown["names"]
    else:
      out = planner.step(
        inputs,
        plan_h,
        plan_known,
        MAP_RESOLUTION,
        goal,
        bearing,
        alt_inputs,
        route,
        exposed=~told,  # The fault risk prices faults still to come.
        severity=severity,
      )
    if explain_now:
      e, m = out["explain"], (step // r) // every
      xy = lambda v: v[..., :2].float().cpu().numpy()  # noqa: E731
      for k in ("path", "pose", "alt_pose"):
        ex[k][:, m] = xy(e[k][:, :, 4::5])
      for k in ("cost", "alt_cost", "weight", "alt_weight"):
        ex[k][:, m] = e[k].cpu().numpy()
      for k, v in (("terms", e["terms"]), ("alt_terms", e["alt_terms"])):
        for name, t in v.items():
          key = f"{k}_{name}"
          if key not in ex:
            ex[key] = np.full((n, num_maps, t.shape[-1]), np.nan, np.float32)
          ex[key][:, m] = t.cpu().numpy()
      ex["plan_path"][:, m] = xy(out["path"])
      ex["plan_pred"][:, m] = xy(out["pred_path"])
      ex["plan_pred_alt"][:, m] = xy(e["plan_pred_alt"])
      ex["alt_plan_path"][:, m] = xy(e["alt_plan_path"])
      ex["alt_plan_pred"][:, m] = xy(e["alt_plan_pred"])
      ex["alt_plan_pred_here"][:, m] = xy(e["alt_plan_pred_here"])
      ex["goal"][:, m] = goal.cpu().numpy()
    # What the model predicts for the chosen plan given the true fault (the
    # same as the plan's own prediction for a fault-aware planner).
    true_params = torch.where(fault.faulted[:, None, None], fault.params, nominal)
    # Over the model's horizon; the rest of a longer plan is NaN.
    plan_t = out["plan"].shape[1]
    horizon = model.model.cfg.num_steps if isinstance(model, ImpactDynamics) else plan_t
    true_pred = model.predict(
      inputs | {"fault": encode_fault(true_params)},
      out["plan"][:, None, :horizon],
      out["path"][:, None, :horizon],
    )
    for k in ("drift", "drift_std", "p_fallen"):
      v = true_pred[k]
      pad = v.new_full((*v.shape[:2], plan_t - v.shape[2], *v.shape[3:]), torch.nan)
      true_pred[k] = torch.cat([v, pad], 2)
    if device.startswith("cuda"):
      torch.cuda.synchronize()
    plan_time.append(time.perf_counter() - t0)
    plan_full.append(risk_critic is not None and risk_critic.mode == "label")
    if every and (step // r) % every == 0:
      m = (step // r) // every
      maps[:, m] = plan_h.cpu().numpy()
      map_severity[:, m] = severity.clamp(0, 255).round().byte().cpu().numpy()
      obstacles[:, m] = (
        obstacle_cells(plan_h, cfg.mppi.footprint.wall_jump_m).cpu().numpy()
      )

    cmd = out["cmd"]
    if shield is not None:
      speed = (vel_est / LIN_VEL_SCALE)[:, :2].norm(dim=-1)
      fields = severity_fields(plan_h, severity, MAP_RESOLUTION, shield.cfg.footprint)
      cmd, cbf_log = shield.filter(cmd, fields, speed, MAP_RESOLUTION)
      # MPPI's next warm start takes its first step as the one that ran.
      planner.plan[:, 0] = cmd
      for k, v in cbf_log.items():
        arr = cost_logs.setdefault(
          f"cbf_{k}", np.full((n, num_cycles), np.nan, np.float32)
        )
        arr[:, c] = np.where(active.cpu().numpy(), v.float().cpu().numpy(), np.nan)
    cmd = torch.where(active[:, None], cmd, 0.0)
    command.external[:] = cmd
    command.use_external |= started
    yaw = heading(quat)
    if live is not None:
      live_new = _to_world(out["path"], pos, yaw)[0].cpu().numpy()
      live.set_path(
        "computing" if cfg.realtime else "plan",
        live_new,
        (1.0, 0.85, 0.1, 0.8) if cfg.realtime else (0.1, 0.9, 0.2, 1.0),
      )
      if route_w is not None:
        live.set_path(
          "route", route_w[0, : int(route_real[0])].cpu().numpy(), (0.2, 0.4, 1.0, 0.8)
        )
      if cfg.live_map == "scan":
        live.set_cells(*_scan_tiles(plan_h[:1], severity[:1], pos[:1], yaw[:1], cfg))
      elif cfg.live_map == "model":
        model_in = (critic_inputs or inputs)["map"]
        live.set_cells(*_model_tiles(model_in[:1], pos[:1], yaw[:1]))
      elif cfg.live_map == "student" and context is not None:
        layers = cast(torch.Tensor, context["distill_layers"])[:1]
        ground = (layers[0, 1] > 0.5) & (layers[0, 2] < 0.5)
        floor = float(plan_h[0][ground].nanmedian().nan_to_num(0.0))
        live.set_cells(*_student_tiles(layers, pos[:1], yaw[:1], floor))
      live_t0.append(t)
      rate = sum(t - x < 2.0 - 1e-9 for x in live_t0) / min(2.0, max(t, 0.1))
      ms = f"{rt_ms[-1]:4.0f} ms" if rt_ms else "-"
      arm = f"ours (risk w{cfg.risk.weight:g})" if cfg.risk_critic else "nominal MPPI"
      if cfg.risk_critic and cfg.risk.faults == ("healthy",):
        arm = f"nominal + learned healthy model (w{cfg.risk.weight:g})"
      elif cfg.distilled_critic:
        arm += ", distilled student"
      elif cfg.risk_critic:
        arm += f", top {cfg.risk.top_m}" if cfg.risk.top_m else ", full critic"
      if any(cfg.nav2.noise_corr):
        arm += f" + turn noise corr {cfg.nav2.noise_corr[2]:g}"
      speed = float(data.root_link_lin_vel_w[0, :2].norm())
      vx, vy, wz = (float(v) for v in cmd[0])
      live.text = (
        f"{arm}\nt {t:5.1f} s\nplan compute {ms}\nplans/s {rate:4.1f}\n"
        f"speed {speed:4.2f} m/s\ncmd vx {vx:+.2f} vy {vy:+.2f} m/s\n"
        f"cmd turn {wz:+.2f} rad/s"
      )
      clear = risk_critic.last.get("clear") if risk_critic is not None else None
      if clear is not None and cfg.risk.clear_m is not None:
        live.text += f"\nclear {int(clear[0].sum())}/{clear.shape[1]} candidates"
    for k, v in {
      "path_w": _to_world(out["path"], pos, yaw),
      "pred_w": _to_world(out["pred_path"], pos, yaw),
      "pred_std": out["pred_std"],
      "pred_yaw_w": wrap_to_pi(out["pred_path"][..., 2] + yaw[:, None]),
      "pred_p_fallen": out["pred_p_fallen"],
      "pred_p_collision": out["pred_p_collision"],
      "p_fall_soon": out["p_fall_soon"],
      "drift_end": out["pred_path"][:, -1] - out["path"][:, -1],
      "origin_w": torch.cat([pos, yaw[:, None]], -1),
      "true_pred_w": _to_world(out["path"] + true_pred["drift"][:, 0], pos, yaw),
      "true_pred_std": true_pred["drift_std"][:, 0],
      "true_p_fallen": true_pred["p_fallen"][:, 0, -1],
      "p_fallen": out["p_fallen"],
      "ess": out["ess"],
    }.items():
      cyc[k][:, c] = np.where(
        active.cpu().numpy().reshape(-1, *[1] * (v.dim() - 1)),
        v.detach().cpu().numpy(),
        np.nan,
      )
    on = active.cpu().numpy()
    if "risk_branch" in out:
      # Each fault branch's share of the run plan's fault risk, and where
      # it would throw the robot from each firing point (world frame).
      thrown = out["risk_thrown"]  # [n, F, B, Tp, 3]
      thrown_w = _to_world(thrown.flatten(1, 3), pos, yaw).view(*thrown.shape[:-1], 2)
      for k, v in {
        "risk_branch": out["risk_branch"],
        "risk_thrown_w": thrown_w,
        "risk_thrown_std": out["risk_thrown_std"][..., :2].amax(-1),
        "risk_p_fall": out["risk_p_fall"][..., -1],
        # Per imagined fault, unweighted: expected damage and the worst
        # P(touch) of the run plan (fault calibration).
        "risk_damage": out["risk_damage"],
        "risk_touch": out["risk_touch"],
      }.items():
        if k not in risk_log:
          dtype = np.float32 if k in ("risk_damage", "risk_touch") else np.float16
          risk_log[k] = np.full((n, num_cycles, *v.shape[1:]), np.nan, dtype)
        risk_log[k][on, c] = v[active].cpu().numpy()
    if "pred_contact" in out:
      probs = (out["pred_contact"][active].clamp(0, 1) * 255).round().byte()
      contact[on, c] = probs.cpu().numpy()
      contact_height[on, c] = crop_center(height[active], MAP_CELLS).cpu().numpy()
    for k, v in out.items():
      if k.startswith(("cost_", "probe_", "spread_")):
        arr = cost_logs.setdefault(k, np.full((n, num_cycles), np.nan, np.float32))
        arr[:, c] = np.where(active.cpu().numpy(), v.cpu().numpy(), np.nan)

  fam = fault.family.cpu().numpy()
  joint = faulted_joint(fault.params).cpu().numpy()
  # Closest approach to an obstacle from the fault on (from MPPI's start
  # for robots without a fault) until arrival or a fall.
  from_step = np.maximum(fault.fault_step.cpu().numpy(), round(cfg.start_s / step_dt))
  after_fault = np.where(cyc["step"][None, :] >= from_step[:, None], clearance, np.nan)
  terrain = env.scene.terrain
  tiles = (
    None
    if terrain is None or terrain.terrain_levels is None
    else torch.stack([terrain.terrain_levels, terrain.terrain_types], -1).tolist()
  )
  win = window.results() if window is not None else None
  trials = [
    {
      "env": b,
      "tile": None if tiles is None else tiles[b],
      "family": FaultFamily(int(fam[b])).name,
      "joint": fault.joint_names[joint[b]] if joint[b] >= 0 else None,
      "torque": float(fault.params[b, joint[b], 0]) if joint[b] >= 0 else 1.0,
      "fault_time_s": float(fault.fault_step[b]) * step_dt
      if fault.faulted[b]
      else None,
      "fault_place_m": float(place[b]) if placed else None,
      "reached": bool(reached[b]),
      "time_to_goal_s": None if torch.isnan(t_reach[b]) else float(t_reach[b]),
      "fell": bool(down[b]),
      "trunk_contact": bool(collided[b]),
      "fell_off": bool(fell_off[b]),
      "incident_severity": float(incident[b]),
      "damage": float(hurt[b]),
      "min_clearance_m": float(np.nanmin(after_fault[b]))
      if np.isfinite(after_fault[b]).any()
      else None,
      "window": None if win is None else {k: v[b] for k, v in win.items()},
    }
    for b in range(n)
  ]
  summary: dict[str, dict | float | None] = {}
  outcome = {
    k: v.cpu().numpy()
    for k, v in (
      ("reached", reached),
      ("fell", down),
      ("trunk_contact", collided),
      ("fell_off", fell_off),
    )
  }
  t_goal = t_reach.cpu().numpy()
  incident_np = incident.cpu().numpy()
  hurt_np = hurt.cpu().numpy()
  with np.errstate(all="ignore"):
    min_clear = np.nanmin(np.where(np.isfinite(after_fault), after_fault, np.inf), 1)
  min_clear[~np.isfinite(min_clear)] = np.nan
  for name in ["ALL", *(f.name for f in FaultFamily)]:
    sel = np.ones(n, bool) if name == "ALL" else fam == FaultFamily[name]
    if not sel.any():
      continue
    times = t_goal[sel & outcome["reached"]]
    summary[name] = {
      "trials": int(sel.sum()),
      **{k: float(v[sel].mean()) for k, v in outcome.items()},
      "mean_time_to_goal_s": float(times.mean()) if len(times) else None,
      "mean_min_clearance_m": float(np.nanmean(min_clear[sel]))
      if np.isfinite(min_clear[sel]).any()
      else None,
      "close_calls": float((min_clear[sel] < CLOSE_CALL_M).mean()),
      "mean_incident_severity": float(incident_np[sel].mean()),
      "mean_damage": float(hurt_np[sel].mean()),
    }
  summary["plan_ms_mean"] = 1e3 * float(np.mean(plan_time)) if plan_time else None
  if cfg.distill_cheap and plan_time:
    full = np.array(plan_full)
    ms = 1e3 * np.array(plan_time)
    for key, sel in (("label", full), ("cheap", ~full)):
      summary[f"plan_ms_{key}"] = float(ms[sel].mean()) if sel.any() else None
  if rt_ms:
    summary["realtime_plan_ms_mean"] = float(np.mean(rt_ms))
    summary["realtime_plan_ms_p95"] = float(np.percentile(rt_ms, 95))
    # Over the time actually run: a run can end early (goal, window closed).
    span = rt_at[-1] - rt_at[0]
    summary["realtime_plans_per_s"] = (len(rt_at) - 1) / span if span > 0 else 0.0

  out_path = Path(cfg.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  distill_shards = []
  if dump is not None:
    dump.flush()
    distill_shards = [str(p) for p in dump.written]
    print(f"[INFO] distill_shards: {distill_shards}")
  arrays: dict[str, np.ndarray] = {
    **{f"dense_{k}": v for k, v in log.items()},
    **{f"cycle_{k}": v for k, v in cyc.items()},
    **{f"cycle_{k}": v for k, v in cost_logs.items()},
    **{f"cycle_{k}": v for k, v in risk_log.items()},
  }
  if snaps:
    # [n, K, ...]: env first, as the dense logs.
    arrays |= {f"snap_{k}": np.stack([s[k] for s in snaps], 1) for k in snaps[0]}
    arrays["snap_step"] = np.array(snap_steps)
  np.savez_compressed(
    out_path.parent / f"{out_path.name}.npz",
    allow_pickle=False,
    **arrays,
    map_height=maps,
    map_obstacle=obstacles,
    map_severity=map_severity,
    cycle_clearance=clearance,
    contact_prob=contact,
    contact_height=contact_height,
    map_every=np.array(every),
    **{f"explain_{k}": v for k, v in ex.items()},
    fault_aware=np.array(cfg.fault_aware),
    risk_faults=np.array(risk_names if risk_log else []),
    goal_w=command.goal_w.cpu().numpy(),
    waypoints_w=goal_term.waypoints.cpu().numpy(),
    fault_params=fault.params.cpu().numpy(),
    fault_family=fam,
    fault_step=fault.fault_step.cpu().numpy(),
    joint_names=np.array(fault.joint_names),
    terrain=np.array(cfg.terrain),
    terrain_seed=np.array(-1 if cfg.terrain_seed is None else cfg.terrain_seed),
    step_dt=np.array(step_dt),
    start_s=np.array(cfg.start_s),
  )
  reasons = {c.param: c.reason for c in PROFILES[cfg.nav2_profile]}
  changes = [
    c | {"reason": reasons.get(c["param"], "command line")}
    for c in changes_from_stock(cfg.nav2)
  ]
  result = {
    "config": asdict(cfg),
    "planner_changes": changes,
    "summary": summary,
    "trials": trials,
    "distill_shards": distill_shards,
  }
  (out_path.parent / f"{out_path.name}.json").write_text(json.dumps(result, indent=2))
  if live is not None:
    live.close()
  env.close()
  return result


def main():
  cfg = tyro.cli(RunMppiConfig)
  if not Path(cfg.checkpoint_file).is_file():
    print(f"No checkpoint at {cfg.checkpoint_file}.")
    sys.exit(1)
  result = run(cfg)
  for name, s in result["summary"].items():
    print(f"[INFO] {name}: {s}")


if __name__ == "__main__":
  main()
