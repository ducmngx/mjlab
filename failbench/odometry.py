"""The robot's own odometry for FailBench's impact-model inputs.

On the real Go2 the planner holds no true velocity: it reads the dog's
leg-inertial odometry (fim-nav PLAN 2). FailBench data therefore replays the
fim-nav sim's estimator (``failbench/vendor/leg_inertial_odom.py``, their
``SimOdometry``) on each trial's true physics, the way their sim node feeds it:

- every physics step: time, base position and orientation, world linear and
  body angular velocity (``PhysicsLog``, a per-substep metric term, logs them
  from the free joint's qpos / qvel, the only state current mid-step);
- every control step: joint positions and velocities and the four feet's
  normal contact forces.

``replay_trial`` runs one trial through the estimator on CPU
(``failbench/data/relabel_odom.py`` fans trials out over cores) with the
estimator's training randomisation (``train_mix``: LiDAR-fused 85 %, legs only
15 %, sensor magnitudes drawn per trial).
"""

from __future__ import annotations

import numpy as np
import torch

from failbench.vendor import leg_inertial_odom as lio
from mjlab.managers.metrics_manager import MetricsTermCfg

PHYSICS_LOG_TERM = "physics_log"
PHYS_COLUMNS = 13
"""pos_w (3), quat_wxyz (4), lin_vel_w (3), ang_vel_b (3)."""
FOOT_ORDER = ("FL", "FR", "RL", "RR")
"""The estimator's foot order; its joint order is ``canonical_order``."""


class PhysicsLog:
  """Per-substep metric term: logs the robot's free-joint state into
  ``buf[env, physics_step]`` once ``start`` has allocated it, and reports 0."""

  def __init__(self, cfg: MetricsTermCfg, env):
    self._env = env
    robot = env.scene["robot"]
    self._q = robot.indexing.free_joint_q_adr
    self._v = robot.indexing.free_joint_v_adr
    self._data = robot.data.data
    self.buf: torch.Tensor | None = None
    self._zero = torch.zeros(env.num_envs, device=env.device)
    self._rows = torch.arange(env.num_envs, device=env.device)

  def start(self, num_physics_steps: int) -> None:
    self.buf = torch.zeros(
      self._env.num_envs,
      num_physics_steps,
      PHYS_COLUMNS,
      device=self._env.device,
    )

  def reset(self, env_ids=None) -> None:
    pass

  def __call__(self, env) -> torch.Tensor:
    if self.buf is not None:
      dec = env.cfg.decimation
      k = env.episode_length_buf * dec + (env._sim_step_counter - 1) % dec
      k = k.clamp(max=self.buf.shape[1] - 1)
      row = torch.cat([self._data.qpos[:, self._q], self._data.qvel[:, self._v]], -1)
      self.buf[self._rows, k] = row
    return self._zero


def physics_log_cfg() -> MetricsTermCfg:
  return MetricsTermCfg(func=PhysicsLog, per_substep=True)


def canonical_order(joint_names) -> np.ndarray:
  """Indices into ``joint_names`` giving the estimator's joint order (hips FL
  FR RL RR, then thighs, then calves)."""
  names = [str(n) for n in joint_names]
  return np.array(
    [
      names.index(f"{leg}_{t}_joint")
      for t in ("hip", "thigh", "calf")
      for leg in FOOT_ORDER
    ]
  )


def replay_trial(
  phys: np.ndarray,
  reset: np.ndarray,
  joint_pos: np.ndarray,
  joint_vel: np.ndarray,
  foot_force: np.ndarray,
  physics_dt: float,
  decimation: int,
  num_steps: int,
  seed: int,
) -> np.ndarray:
  """The estimator over one trial's first ``num_steps`` control steps.

  ``phys`` [S, 13] per physics step (``PHYS_COLUMNS``); ``reset`` [19]:
  position, quaternion and canonical joint positions at the reset (time 0);
  ``joint_pos`` / ``joint_vel`` [T, 12] (canonical) and ``foot_force``
  [T, 4] per control step, row ``t`` after control step ``t`` (row 0 is the
  reset). Returns [num_steps + 1, 9] per control step: body linear velocity,
  body angular velocity and projected gravity as the estimator sees them
  (row 0 NaN).
  """
  odo = lio.SimOdometry(seed=seed, mix=lio.TRAINING_MIX)
  odo.reset(0.0, reset[0:3], reset[3:7], reset[7:19], index=0)
  out = np.full((num_steps + 1, 9), np.nan)
  for t in range(1, num_steps + 1):
    for k in range((t - 1) * decimation, t * decimation):
      f = phys[k]
      odo.physics_step((k + 1) * physics_dt, f[0:3], f[3:7], f[7:10], f[10:13])
    odo.control_step(
      t * decimation * physics_dt, joint_pos[t], joint_vel[t], foot_force[t]
    )
    _, q = odo.pose()
    v, w = odo.twist()
    out[t, 0:3], out[t, 3:6] = v, w
    out[t, 6:9] = _projected_gravity(q)
  return out


def _projected_gravity(q_wxyz: np.ndarray) -> np.ndarray:
  """World -z in the body frame of the body-to-world rotation ``q``."""
  w, x, y, z = q_wxyz
  # Third row of R (body -> world), negated: R^T @ (0, 0, -1).
  return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
