"""Add the robot's odometry to raw FailBench shards (CPU).

For each raw shard generated with ``--odometry`` (``<shard>_odom_in.npz``
beside ``<shard>.npz``), replays the fim-nav estimator over every kept trial
from its reset (``failbench.odometry.replay_trial``) and writes, over the
trial's window as the raw shard cuts it, ``<shard>_odom.npz``:
``dense_odom_lin_vel_b``, ``dense_odom_ang_vel_b`` and
``dense_odom_projected_gravity`` ``[B, T, 3]`` (NaN for dropped trials).
``failbench.data.build --odometry`` reads them as the state's velocity,
angular velocity and gravity. Each trial draws its own estimator
configuration (``train_mix``), seeded by (terrain seed, round, env).

About 2 CPU s per trial: run on a CPU node with many cores
(``failbench/cluster/relabel_odom.sbatch``). Existing outputs are skipped,
so a rerun resumes.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from failbench.odometry import replay_trial

ODOM_KEYS = ("lin_vel_b", "ang_vel_b", "projected_gravity")

_IN: dict[str, np.ndarray] = {}


@dataclass(frozen=True)
class RelabelOdomConfig:
  raw: tuple[str, ...]
  """Raw shards (``<shard>.npz``; ``<shard>_odom_in.npz`` beside each)."""
  workers: int = 0
  """Processes; 0 = ``SLURM_CPUS_PER_TASK`` or every core."""
  delete_inputs: bool = False
  """Remove ``<shard>_odom_in.npz`` (about 1 GB) once its output is written."""


def odom_paths(raw: Path) -> tuple[Path, Path]:
  return raw.with_name(f"{raw.stem}_odom_in.npz"), raw.with_name(f"{raw.stem}_odom.npz")


def _trial(b: int) -> tuple[int, np.ndarray]:
  a = _IN
  out = replay_trial(
    a["phys"][b],
    a["reset"][b],
    a["joint_pos"][b],
    a["joint_vel"][b],
    a["foot_force"][b],
    float(a["physics_dt"]),
    int(a["decimation"]),
    int(a["num_steps"][b]),
    seed=int(a["terrain_seed"]) * 1_000_003 + int(a["round"]) * 10_007 + b,
  )
  rows = int(a["window_start"][b]) + np.arange(int(a["num_t"]))
  return b, out[np.clip(rows, 0, len(out) - 1)].astype(np.float32)


def relabel(raw: Path, workers: int) -> Path | None:
  in_path, out_path = odom_paths(raw)
  if out_path.exists():
    print(f"[relabel_odom] {out_path} exists, skipping.")
    return None
  with np.load(in_path) as f:
    _IN.clear()
    _IN.update({k: f[k] for k in f.files})
  keep = np.flatnonzero(_IN["keep"])
  n, num_t = len(_IN["keep"]), int(_IN["num_t"])
  res = np.full((n, num_t, 9), np.nan, np.float32)
  t0 = time.time()
  # fork: the workers share _IN without pickling it.
  with mp.get_context("fork").Pool(workers) as pool:
    for i, (b, rows) in enumerate(
      pool.imap_unordered(_trial, keep.tolist(), chunksize=8)
    ):
      res[b] = rows
      if (i + 1) % 512 == 0:
        print(
          f"[relabel_odom] {raw.name}: {i + 1}/{len(keep)} ({time.time() - t0:.0f} s)"
        )
  out = {
    f"dense_odom_{k}": res[..., 3 * i : 3 * i + 3] for i, k in enumerate(ODOM_KEYS)
  }
  tmp = out_path.with_name(out_path.stem + ".tmp.npz")
  np.savez_compressed(tmp, allow_pickle=False, **out)
  tmp.rename(out_path)
  print(f"[relabel_odom] {len(keep)} trials in {time.time() - t0:.0f} s -> {out_path}")
  return out_path


def main():
  cfg = tyro.cli(RelabelOdomConfig)
  workers = (
    cfg.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or os.cpu_count() or 1
  )
  for r in cfg.raw:
    raw = Path(r)
    if relabel(raw, workers) is not None and cfg.delete_inputs:
      odom_paths(raw)[0].unlink()


if __name__ == "__main__":
  main()
