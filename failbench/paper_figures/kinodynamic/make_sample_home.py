"""One held-out home sample and the final impact model's prediction on it -> npz.

  PYTHONPATH=$PWD uv run python failbench/paper_figures/kinodynamic/make_sample_home.py \
      <item.npz> <out.npz> [checkpoint]

``item.npz``: one item of the home held-out split (``FailBenchDataset(samples_home,
("val", "test_terrain", "test_fault"), "clean")[i]``, saved with ``np.savez``). The
model is the final no-map, no-latent one (the Go2 critic's, ``fim-nav/critic``); it
reads the state and the history only.
"""

import sys

import numpy as np
import torch
from failbench.faults import JOINT_NAMES
from failbench.mppi.models import ImpactDynamics

CKPT = "benchmark_results/failbench/models/home/nomap_nolat_ft_s0.pt"
HIST_DIM = 36  # state (33) + command (3); the dataset's history adds the latent (16).


def main(item_path: str, out: str, ckpt: str = CKPT) -> None:
  it = dict(np.load(item_path))
  dyn = ImpactDynamics.from_checkpoint(ckpt, "cpu", amp=False)
  steps = dyn.model.cfg.num_steps
  t = lambda k: torch.as_tensor(it[k])[None].float()  # noqa: E731
  inputs = {
    "state": t("state"),
    "history": t("history")[..., :HIST_DIM],
    "fault": t("fault"),
    "him_latent": torch.zeros(1, 16),  # not read
    "map": torch.zeros(1, 2, 64, 64),  # not read
  }
  cs, cp = it["cmd_seq"][:steps], it["cmd_path"][:steps]
  pred = dyn.predict(inputs, torch.tensor(cs)[None, None], torch.tensor(cp)[None, None])
  o = {k: v[0, 0].numpy() for k, v in pred.items()}
  f = it["fault"].reshape(12, 2)
  hit = [j for j in range(12) if not np.allclose(f[j], [1.0, 0.0])]
  joint = JOINT_NAMES[hit[0]] if hit else "healthy"
  pose = it["pose"][:steps]
  err = np.linalg.norm(o["drift"][-1, :2] - (pose[-1, :2] - cp[-1, :2]))
  print(f"failure {joint}; 3 s drift error {err:.3f} m")
  np.savez(
    out,
    state=it["state"],
    history=it["history"][:, :HIST_DIM],
    fault_params=f,
    joint=joint,
    cmd_seq=cs,
    cmd_path=cp,
    pose=pose,
    **o,
  )


if __name__ == "__main__":
  main(*sys.argv[1:])
