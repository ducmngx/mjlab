"""The real-robot plant of the fim-nav stack, for FailBench data generation.

The impact model that runs on the real Go2 has to learn the dynamics the robot
has, not mjlab's training plant. ``use_robot_plant`` swaps the Go2 HIM task's
physics for the collaborator's MuJoCo sim plant (fim-nav
``sim_ws/src/go2_loc/go2_loc/plant.py``, profile ``real_0925b``, the navigation
default; values copied unchanged, identified on their Go2 on 2026-09-25):

- physics 0.002 s, control 50 Hz (decimation 10), implicitfast, elliptic cone,
  impratio 1;
- leg joints: armature / passive damping / dry friction per joint type
  (``JOINT_MODEL``), replacing the MJCF's 0.01 / 0.1 / 0.2;
- payload: a Mid-360, its mount and a Jetson stack on the trunk
  (``PAYLOAD``, 0.785 kg);
- actuators: explicit PD (Kp 40, Kd 1, HIMLoco's gains, as their
  ``go2_him_fb``) recomputed each physics step, 10 ms action delay, then
  Unitree's torque-speed envelope with separate drive and brake curves
  (``EnvelopePdActuator``);
- foot contact: solref (0.005, 1), solimp (0.9, 0.95, 0.001), torsional 0.02,
  rolling 0.01; the feet have contact priority, so these decide every foot
  contact; sliding mu drawn per robot from ``GROUND_MU`` (their ground
  randomisation range, covering tile to carpet).

Not reproduced: their noise on the policy's observations (``POLICY_SENSORS``:
gyro 0.0055 rad/s, joint velocity 0.04 rad/s, small next to the gait) and the
MJCF calf guards (the same total mass, 15.206 kg).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np
import torch
from go2_him.him.env_cfg import FOOT_GEOMS
from go2_him.robot.go2_constants import (
  HIP_EFFORT_LIMIT,
  KNEE_EFFORT_LIMIT,
  get_spec,
)

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.spec_config import CollisionCfg

PHYSICS_DT = 0.002
DECIMATION = 10
"""50 Hz control, as the policy was trained (0.005 s x 4)."""
IMPRATIO = 1.0
KP, KD = 40.0, 1.0
ACTION_DELAY_STEPS = 5
"""10 ms at ``PHYSICS_DT``: the newest action takes effect 5 physics steps
after the policy step that produced it."""

JOINT_TYPES = ("hip", "thigh", "calf")
JOINT_MODEL = {
  "armature": {"hip": 0.0078, "thigh": 0.017, "calf": 0.034},
  "damping": {"hip": 0.24, "thigh": 0.22, "calf": 0.13},
  "frictionloss": {"hip": 0.22, "thigh": 0.21, "calf": 0.90},
}
EFFORT_LIMIT = {
  "hip": HIP_EFFORT_LIMIT,
  "thigh": HIP_EFFORT_LIMIT,
  "calf": KNEE_EFFORT_LIMIT,
}

_KNEE = KNEE_EFFORT_LIMIT / HIP_EFFORT_LIMIT
_HV = dict(x1=13.5, x2=30.0, y1=20.2, y2=23.4)
_CALF = dict(
  x1=round(_HV["x1"] / _KNEE, 2),
  x2=round(_HV["x2"] / _KNEE, 2),
  y1=round(_HV["y1"] * _KNEE, 1),
  y2=round(_HV["y2"] * _KNEE, 1),
)
ENVELOPE = {"hip": _HV, "thigh": _HV, "calf": _CALF}
"""Unitree's torque-speed curve per joint type: |tau| up to y1 (driving, the
torque along the joint velocity) or y2 (braking) while |qdot| <= x1 rad/s,
then falling linearly to 0 at x2."""

PAYLOAD = (
  # name, mass (kg), centre in the trunk frame (m), full box size (m)
  ("mid360", 0.265, (0.28, 0.0, 0.083), (0.065, 0.065, 0.060)),
  ("mid360_mount", 0.10, (0.27, 0.0, 0.045), (0.08, 0.07, 0.02)),
  ("jetson_stack", 0.42, (-0.08, 0.0, 0.082), (0.11, 0.09, 0.05)),
)

FOOT_SOLREF = (0.005, 1.0)
FOOT_SOLIMP = (0.9, 0.95, 0.001)
TORSIONAL, ROLLING = 0.02, 0.01
GROUND_MU = (0.5, 1.0)

_FOOT = "^[FR][LR]_foot_collision$"
_COLLISION = r".*_collision\d*"


def _envelope(aw: torch.Tensor, x1, x2, y) -> torch.Tensor:
  """Piecewise-linear limit: y up to x1, 0 at x2 and beyond."""
  return y * ((x2 - aw) / (x2 - x1)).clamp(0.0, 1.0)


@dataclass(kw_only=True)
class EnvelopePdActuatorCfg(IdealPdActuatorCfg):
  """Explicit PD whose torque goes through a drive / brake torque-speed
  envelope (``ENVELOPE``); ``effort_limit`` still caps it (the motor's
  ctrlrange)."""

  x1: float
  x2: float
  y_drive: float
  y_brake: float

  def build(self, entity, target_ids, target_names) -> EnvelopePdActuator:
    return EnvelopePdActuator(self, entity, target_ids, target_names)


class EnvelopePdActuator(IdealPdActuator[EnvelopePdActuatorCfg]):
  param_names = (*IdealPdActuator.param_names, "envelope")

  def initialize(self, mj_model, model, data, device) -> None:
    super().initialize(mj_model, model, data, device)
    c = self.cfg
    row = torch.tensor([c.x1, c.x2, c.y_drive, c.y_brake], device=device)
    n = len(self._target_names)
    self.envelope = row.expand(data.nworld, n, 4).clone()

  @staticmethod
  def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
    tau = pd_torque(params["stiffness"], params["damping"], cmd)
    lim = params["force_limit"]
    tau = tau.clamp(-lim, lim)
    e = params["envelope"]
    x1, x2, y_drive, y_brake = e[..., 0], e[..., 1], e[..., 2], e[..., 3]
    aw = cmd.vel.abs()
    drive = tau * cmd.vel > 0
    env = torch.where(
      drive, _envelope(aw, x1, x2, y_drive), _envelope(aw, x1, x2, y_brake)
    )
    return tau.clamp(-env, env)


def robot_articulation() -> EntityArticulationInfoCfg:
  actuators = []
  for t in JOINT_TYPES:
    e = ENVELOPE[t]
    actuators.append(
      EnvelopePdActuatorCfg(
        target_names_expr=(f".*_{t}_joint",),
        stiffness=KP,
        damping=KD,
        effort_limit=EFFORT_LIMIT[t],
        armature=JOINT_MODEL["armature"][t],
        viscous_damping=JOINT_MODEL["damping"][t],
        frictionloss=JOINT_MODEL["frictionloss"][t],
        delay_min_lag=ACTION_DELAY_STEPS,
        delay_max_lag=ACTION_DELAY_STEPS,
        x1=e["x1"],
        x2=e["x2"],
        y_drive=e["y1"],
        y_brake=e["y2"],
      )
    )
  return EntityArticulationInfoCfg(
    actuators=tuple(actuators), soft_joint_pos_limit_factor=0.9
  )


def _box_inertia(mass: float, size) -> np.ndarray:
  a, b, c = size
  return np.array(
    [
      mass / 12.0 * (b * b + c * c),
      mass / 12.0 * (a * a + c * c),
      mass / 12.0 * (a * a + b * b),
    ]
  )


def robot_spec(base_spec_fn=get_spec) -> mujoco.MjSpec:
  """The Go2 spec plus the payload, each item a jointless child body of the
  trunk (rigidly attached, its mass and box inertia explicit)."""
  spec = base_spec_fn()
  trunk = spec.body("trunk")
  for name, mass, pos, size in PAYLOAD:
    body = trunk.add_body(name=f"payload_{name}", pos=pos)
    body.mass = mass
    body.inertia = _box_inertia(mass, size)
    body.explicitinertial = True
  return spec


ROBOT_COLLISION = CollisionCfg(
  geom_names_expr=(_COLLISION,),
  contype=1,
  conaffinity=1,
  solref={_FOOT: FOOT_SOLREF, ".*": (0.01, 1)},
  solimp={_FOOT: FOOT_SOLIMP},
  condim={_FOOT: 6, _COLLISION: 1},
  priority={_FOOT: 1, ".*": 0},
  friction={_FOOT: (1.0, TORSIONAL, ROLLING)},
)


def use_robot_plant(cfg: ManagerBasedRlEnvCfg) -> None:
  """Swap the Go2 HIM task's plant for the robot's, mutating ``cfg``."""
  cfg.sim.mujoco.timestep = PHYSICS_DT
  cfg.decimation = DECIMATION
  cfg.sim.mujoco.impratio = IMPRATIO
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.integrator = "implicitfast"
  robot = cfg.scene.entities["robot"]
  assert isinstance(robot, EntityCfg)
  base_spec_fn = robot.spec_fn
  cfg.scene.entities["robot"] = replace(
    robot,
    spec_fn=lambda: robot_spec(base_spec_fn),
    collisions=(ROBOT_COLLISION,),
    articulation=robot_articulation(),
  )
  cfg.events["ground_mu"] = EventTermCfg(
    func=dr.geom_friction,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOMS),
      "operation": "abs",
      "ranges": GROUND_MU,
      "shared_random": True,
    },
  )
