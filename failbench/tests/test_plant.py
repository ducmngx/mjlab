"""The robot plant's torque-speed envelope (failbench/plant.py)."""

import torch
from failbench.plant import ENVELOPE, EnvelopePdActuator

from mjlab.actuator.actuator import ActuatorCmd


def _law(tau: float, vel: float, joint: str = "hip") -> float:
  e = ENVELOPE[joint]
  params = {
    "stiffness": torch.tensor([[1.0]]),
    "damping": torch.tensor([[0.0]]),
    "force_limit": torch.tensor([[100.0]]),
    "envelope": torch.tensor([[[e["x1"], e["x2"], e["y1"], e["y2"]]]]),
  }
  z = torch.zeros(1, 1)
  cmd = ActuatorCmd(
    position_target=torch.tensor([[tau]]),
    velocity_target=z,
    effort_target=z,
    pos=z,
    vel=torch.tensor([[vel]]),
  )
  return float(EnvelopePdActuator.control_law(params, cmd))


def test_envelope_drive_and_brake():
  e = ENVELOPE["hip"]
  # Flat up to x1: drive (torque along the motion) caps at y1, braking at y2.
  assert abs(_law(50.0, 5.0) - e["y1"]) < 1e-4
  assert abs(_law(-50.0, 5.0) + e["y2"]) < 1e-4
  # Halfway from x1 to x2 the cap is half.
  mid = (e["x1"] + e["x2"]) / 2
  assert abs(_law(50.0, mid) - e["y1"] / 2) < 1e-4
  # Zero beyond x2; small torques pass unchanged.
  assert _law(50.0, e["x2"] + 1.0) == 0.0
  assert _law(3.0, 1.0) == 3.0
